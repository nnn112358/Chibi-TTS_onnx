# Author: @nnn112358
"""torch.randn 互換乱数、ストリーミング Source-Filter ボコーダ、WAV 書き出し。"""
import math
import wave as wavfile
from pathlib import Path

import numpy as np

F32 = np.float32
VOCODER_BLOCK = 64
PHASE_SCALE = 1 << 24


# ---------------------------------------------------------------- 乱数（torch.randn 互換）
def _box_muller(uniform: np.ndarray) -> np.ndarray:
    u = uniform.reshape(-1, 2, 8)
    radius = np.sqrt(-2 * np.log(1 - u[:, 0]))
    theta = F32(2 * math.pi) * u[:, 1]
    return np.stack((radius * np.cos(theta), radius * np.sin(theta)), axis=1).reshape(-1)


class Randn:
    """torch.randn(size, generator=Generator().manual_seed(seed)) と同一の乱数列を逐次生成する。"""

    def __init__(self, seed: int, size: int):
        assert size >= 16
        self.state = np.random.RandomState(seed)
        self.tail = size % 16
        self.body = size - self.tail
        self.ready = np.empty(0, F32)

    def _uniform(self, count: int) -> np.ndarray:
        raw = np.frombuffer(self.state.bytes(4 * count), "<u4") & 0xFFFFFF
        return raw.astype(F32) * F32(2.0**-24)

    def read(self, n: int) -> np.ndarray:
        short = n - len(self.ready)
        if short > 0:
            count = -(-short // 16) * 16
            is_last = self.body - count < 16
            count = self.body if is_last else count
            self.body -= count

            chunks = [self.ready, _box_muller(self._uniform(count))]
            if is_last and self.tail:
                self._uniform(self.tail)
                chunks.append(np.empty(self.tail, F32))
            self.ready = np.concatenate(chunks)
            if is_last and self.tail:
                self.ready[-16:] = _box_muller(self._uniform(16))

        out = self.ready[:n]
        self.ready = self.ready[n:]
        return out


def torch_randn(seed: int, *shape: int) -> np.ndarray:
    size = math.prod(shape)
    return Randn(seed, size).read(size).reshape(shape)


# ---------------------------------------------------------------- Source-Filter ボコーダ
def _hann(n: int) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(F32)


def _lifter(size: int, first: int) -> np.ndarray:
    scale = 1 / (1 + np.arange(first, first + size, dtype=F32) / 4)
    if first == 0:
        scale[0] = 2
    return scale


def _cepstrum_response(causal: np.ndarray, anticausal: np.ndarray | None, fft_size: int) -> np.ndarray:
    """ケプストラム → 周波数応答 exp(FFT(c))。"""
    buf = np.zeros((len(causal), fft_size), F32)
    buf[:, : causal.shape[1]] = causal
    if anticausal is not None:
        buf[:, fft_size - anticausal.shape[1] :] = anticausal[:, ::-1]
    spec = np.fft.rfft(buf)
    return np.exp(np.clip(spec.real, -14, 6) + 1j * spec.imag)


def _overlap_add(frames: np.ndarray, hop: int) -> np.ndarray:
    """窓長 = 4 * hop のフレーム列を重ね合わせる。"""
    parts = frames.reshape(len(frames), 4, hop)
    out = np.zeros((len(frames) + 3, hop), F32)
    for j in range(4):
        out[j : j + len(frames)] += parts[:, j]
    return out.reshape(-1)


class _StreamingStftFilter:
    """torch.stft / istft (center=True) と同等の STFT フィルタをブロック単位で逐次実行する。"""

    def __init__(self, fft_size: int, hop: int, total_samples: int):
        self.fft = fft_size
        self.hop = hop
        self.window = _hann(fft_size)
        self.remaining = total_samples
        self.source = np.zeros(fft_size // 2, F32)
        self.shaped = np.zeros((3, fft_size), F32)
        self.weight = np.zeros((3, fft_size), F32)
        self.skip = fft_size // 2
        self.frame_pos = 0

    def push(self, source: np.ndarray, respond, end: bool = False) -> np.ndarray:
        pad = np.zeros(self.fft if end else 0, F32)
        self.source = np.concatenate((self.source, source, pad))

        count = max((len(self.source) - self.fft) // self.hop + 1, 0)
        if not count:
            return np.empty(0, F32)

        segments = np.lib.stride_tricks.sliding_window_view(self.source, self.fft)[:: self.hop][:count]
        response = respond(self.frame_pos, self.frame_pos + count)
        shaped = np.fft.irfft(np.fft.rfft(segments * self.window) * response, self.fft).astype(F32) * self.window

        self.frame_pos += count
        self.source = self.source[count * self.hop :]
        self.shaped = np.concatenate((self.shaped, shaped))
        win_sq = np.broadcast_to(self.window * self.window, shaped.shape)
        self.weight = np.concatenate((self.weight, win_sq))

        done = slice(3 * self.hop + self.skip, (3 + count) * self.hop)
        out = _overlap_add(self.shaped, self.hop)[done] / _overlap_add(self.weight, self.hop)[done]

        self.skip = max(self.skip - count * self.hop, 0)
        self.shaped = self.shaped[-3:].copy()
        self.weight = self.weight[-3:].copy()

        out = out[: self.remaining]
        self.remaining -= len(out)
        return out


def _pulse_train(
    f0: np.ndarray,
    next_f0: float,
    phase: int,
    sample_rate: int,
    hop: int,
    harmonic_limit: float,
) -> tuple[np.ndarray, int]:
    """帯域制限パルス列（平均パワー 1）と次の位相（2^24 分の 1 周単位の整数）を返す。"""
    knots = np.log(np.maximum(np.append(f0, next_f0), 1)).astype(F32)
    ramp = np.arange(hop, dtype=F32) / hop
    freq = np.exp(knots[:-1, None] * (1 - ramp) + knots[1:, None] * ramp)

    within = np.cumsum(freq / F32(sample_rate), axis=1, dtype=np.float64).astype(F32)
    cycles = within[:, -1]
    steps = np.round((cycles - np.floor(cycles)) * PHASE_SCALE).astype(np.int64)
    total = phase + np.cumsum(steps)
    start = ((total - steps) % PHASE_SCALE).astype(F32) / F32(PHASE_SCALE)

    cycles = (within + start[:, None]).reshape(-1)
    theta = F32(2 * math.pi) * (cycles - np.floor(cycles))
    harmonics = np.maximum(F32(harmonic_limit * sample_rate) / freq.reshape(-1), 1)
    whole = np.floor(harmonics)

    denom = 2 * np.sin(theta / 2)
    tiny = np.abs(denom) < 1e-6
    core = np.where(
        tiny,
        whole,
        np.sin((whole + F32(0.5)) * theta) / np.where(tiny, F32(1), denom) - F32(0.5),
    )
    wave = (core + (harmonics - whole) * np.cos((whole + 1) * theta)) * np.sqrt(2 / harmonics)
    return wave, int(total[-1]) % PHASE_SCALE


class _PhaseField:
    """調波フィルタに与える位相揺らぎ [サブフレーム, 周波数ビン] を逐次生成する。"""

    def __init__(self, cfg: dict, steps: int, seed: int, depth: float):
        self.width = 2 * cfg["phase_noise_smooth"] + 1
        self.bins = cfg["synth_fft"] // 2 + 1
        self.random = Randn(seed + 104729, (steps + self.width - 1) * self.bins)
        self.white = self.random.read((self.width - 1) * self.bins).reshape(-1, self.bins)

        kernel = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(1, self.width + 1) / (self.width + 2))
        self.kernel = (kernel / np.linalg.norm(kernel)).astype(F32)

        hz = np.arange(self.bins, dtype=F32) * F32(cfg["sample_rate"] / cfg["synth_fft"])
        ramp = (hz - cfg["phase_noise_start"]) / (cfg["phase_noise_full"] - cfg["phase_noise_start"])
        self.depth = F32(depth)
        self.ramp = np.clip(ramp, 0, 1).astype(F32)

    def read(self, count: int) -> np.ndarray:
        fresh = self.random.read(count * self.bins).reshape(count, self.bins)
        white = np.concatenate((self.white, fresh))
        self.white = white[count:].copy()
        smoothed = sum(w * white[j : j + count] for j, w in enumerate(self.kernel))
        return smoothed * self.depth * self.ramp


def vocode(
    cfg: dict,
    f0: np.ndarray,
    harmonic_cep: np.ndarray,
    noise_cep: np.ndarray,
    seed: int,
    phase_depth: float,
    block: int | None = None,
):
    """F0 [T] と調波・雑音ケプストラム係数から 24 kHz 波形をブロック単位で生成する generator。"""
    block = block or VOCODER_BLOCK
    frames = len(f0)
    hop = cfg["hop"]
    causal = cfg["cep_causal"]
    anti = cfg["cep_anti"]
    noise_order = cfg["noise_cep"]

    h_steps = hop // cfg["synth_hop"]
    n_steps = hop // cfg["noise_hop"]
    h_lifter = np.concatenate((_lifter(causal, 0), _lifter(anti, 1)))
    n_lifter = _lifter(noise_order, 0)
    h_gain = harmonic_cep[:, causal + anti :].reshape(-1)
    n_gain = noise_cep[:, noise_order:].reshape(-1)

    phase_field = _PhaseField(cfg, h_steps * frames + 3, seed, phase_depth) if phase_depth > 0 else None

    def harmonic_response(a: int, b: int) -> np.ndarray:
        sub = np.minimum(np.arange(a, b), h_steps * frames - 1)
        here = sub // h_steps
        following = np.minimum((sub + 1) // h_steps, frames - 1)
        env = F32(0.5) * (harmonic_cep[here, : causal + anti] + harmonic_cep[following, : causal + anti]) * h_lifter
        env[:, 0] += h_gain[sub]
        resp = _cepstrum_response(env[:, :causal], env[:, causal:], cfg["synth_fft"])
        return resp if phase_field is None else resp * np.exp(1j * phase_field.read(b - a))

    def noise_response(a: int, b: int) -> np.ndarray:
        sub = np.minimum(np.arange(a, b), n_steps * frames - 1)
        env = noise_cep[sub // n_steps, :noise_order] * n_lifter
        env[:, 0] += n_gain[sub]
        return _cepstrum_response(env, None, cfg["noise_fft"])

    total_samples = frames * hop
    h_filter = _StreamingStftFilter(cfg["synth_fft"], cfg["synth_hop"], total_samples)
    n_filter = _StreamingStftFilter(cfg["noise_fft"], cfg["noise_hop"], total_samples)
    noise_rng = Randn(seed, total_samples)
    phase = 0
    pending_h = np.empty(0, F32)
    pending_n = np.empty(0, F32)

    for start in range(0, frames, block):
        stop = min(start + block, frames)
        is_end = stop == frames
        pulses, phase = _pulse_train(
            f0[start:stop],
            f0[min(stop, frames - 1)],
            phase,
            cfg["sample_rate"],
            hop,
            cfg["harmonic_limit"],
        )
        pending_h = np.concatenate((pending_h, h_filter.push(pulses, harmonic_response, is_end)))
        pending_n = np.concatenate((pending_n, n_filter.push(noise_rng.read((stop - start) * hop), noise_response, is_end)))

        ready = min(len(pending_h), len(pending_n))
        yield pending_h[:ready] + pending_n[:ready]
        pending_h = pending_h[ready:].copy()
        pending_n = pending_n[ready:].copy()


def _cosine_rise(x: np.ndarray) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))


def edge_gain(lead_frames: int, trail_frames: int, total_samples: int, hop: int, start: int, stop: int) -> np.ndarray:
    """文頭・文末の無音区間を滑らかにフェードするゲイン曲線。"""
    pos = np.arange(start, stop, dtype=F32)
    lead = lead_frames * hop / 4
    trail = trail_frames * hop / 4
    up = (pos - lead) / max(lead, 1) if lead > 0 else np.ones(stop - start, F32)
    down = (total_samples - trail - pos) / max(trail, 1) if trail > 0 else total_samples - pos
    return (_cosine_rise(up) * _cosine_rise(down)).astype(F32)


def write_wav(path: Path | str, blocks, sample_rate: int) -> int:
    """float32 波形（または波形ブロック列）を 16-bit PCM WAV として保存し、サンプル数を返す。"""
    chunks = [blocks] if isinstance(blocks, np.ndarray) else blocks
    count = 0
    with wavfile.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        for wave in chunks:
            pcm16 = np.round(np.clip(wave, -1, 1) * 32767).astype("<i2")
            f.writeframes(pcm16.tobytes())
            count += len(wave)
    return count
