"""chibi-tts（日本語 TTS, 24 kHz）を onnxruntime と numpy だけで動かす最小推論実装。

CLI:
  uv run --no-project --with onnxruntime --with numpy \\
    python chibi_onnx.py "今日はとてもいい天気ですね。" -o out.wav

Python API:
  from chibi_onnx import ChibiTTS, MODELS_INT8, write_wav
  tts = ChibiTTS()                    # int8 版は ChibiTTS(MODELS_INT8)
  wave = tts.speak("おはようございます。", voice="yamato")
  write_wav("out.wav", wave, tts.sample_rate)

元の実装:
  https://github.com/simulacra-inc/chibi-tts (Apache License 2.0)
  https://github.com/simulacra-inc/chibi-yomi (Apache License 2.0)
"""
import argparse
import ctypes
import json
import math
import wave as wavfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

import chibi_text as text_

F32 = np.float32
ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
MODELS_INT8 = ROOT / "models_int8"

PEAK_AMPLITUDE = 0.99
TOKEN_MARGIN = 12
VOCODER_BLOCK = 64
PHASE_SCALE = 1 << 24


class TooLong(ValueError):
    """1 回で合成できる上限を超えた（speak_stream が文を分割して再試行する）。"""


# ---------------------------------------------------------------- 乱数（torch.randn 互換）
def _box_muller(uniform: np.ndarray) -> np.ndarray:
    u = uniform.reshape(-1, 2, 8)
    radius = np.sqrt(-2 * np.log(1 - u[:, 0]))
    theta = F32(2 * math.pi) * u[:, 1]
    return np.stack((radius * np.cos(theta), radius * np.sin(theta)), axis=1).reshape(-1)


class Randn:
    """torch.randn(size, generator=Generator().manual_seed(seed)) と同一の乱数列を逐次生成する。

    size >= 16 を前提に、MT19937 下位 24 bit → 16 要素ずつの Box-Muller 変換と末尾 16 要素の引き直しを再現する。
    """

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
    """torch.stft / istft (center=True) と同等の STFT フィルタ処理をブロック単位で逐次実行する。"""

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

    # 位相はフレーム内を倍精度累積して float32 に丸め、フレーム間は整数で持ち越す（元実装と同じ丸め）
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


def _edge_gain(lead_frames: int, trail_frames: int, total_samples: int, hop: int, start: int, stop: int) -> np.ndarray:
    """文頭・文末の無音区間を滑らかにフェードするゲイン曲線。"""
    pos = np.arange(start, stop, dtype=F32)
    lead = lead_frames * hop / 4
    trail = trail_frames * hop / 4
    up = (pos - lead) / max(lead, 1) if lead > 0 else np.ones(stop - start, F32)
    down = (total_samples - trail - pos) / max(trail, 1) if trail > 0 else total_samples - pos
    return (_cosine_rise(up) * _cosine_rise(down)).astype(F32)


# ---------------------------------------------------------------- 推論エンジン本体
def _expand_positions(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """音素ごとのフレーム長から、各フレームの対応音素 index と音素内相対位置特徴 [T, 3] を作る。"""
    owner = np.repeat(np.arange(len(frames)), frames)
    owned = frames[owner].astype(F32)
    starts = np.cumsum(frames) - frames
    offset = (np.arange(len(owner)) - starts[owner]).astype(F32)
    relative = (offset + F32(0.5)) / owned
    position = np.stack((relative, 1 - relative, np.log1p(owned) / 4), axis=-1)
    return owner, position


class ChibiTTS:
    def __init__(self, models: Path | str = MODELS, threads: int = 0, low_memory: bool = False):
        """ONNX モデル 4 本と辞書を読み込む。

        low_memory=True の場合、glibc の M_MMAP_THRESHOLD を 1 MiB に下げて空きメモリを即時返却する（Linux 専用）。
        """
        if low_memory:
            try:
                ctypes.CDLL(None).mallopt(-3, 1 << 20)
            except (AttributeError, OSError, TypeError):
                pass

        models_dir = Path(models)
        config = json.loads((models_dir / "config.json").read_text(encoding="utf-8"))
        self.config = config["tts"]
        self.yomi = config["yomi"]
        if tuple(self.config["symbols"]) != text_.SYMBOLS:
            raise ValueError("config.json の記号表が chibi_text.py と一致しません")

        self.voices = self.config["voices"]
        self.sample_rate = self.config["sample_rate"]
        self.chars = {c: i for i, c in enumerate(self.yomi["chars"])}
        self.moras = {m: i for i, m in enumerate(self.yomi["moras"])}

        word_lines = (models_dir / "words.tsv").read_text(encoding="utf-8").splitlines()[1:]
        self.words = dict(line.split("\t") for line in word_lines)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads  # 0 は onnxruntime の自動設定
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_reuse = False

        def load_session(name: str) -> ort.InferenceSession:
            return ort.InferenceSession(str(models_dir / f"{name}.onnx"), opts, providers=["CPUExecutionProvider"])

        self.yomi_reader = load_session("yomi_reader")
        self.yomi_accent = load_session("yomi_accent")
        self.tts_encoder = load_session("tts_encoder")
        self.tts_decoder = load_session("tts_decoder")

    def read(self, text: str) -> tuple[str, list[str], list[int]]:
        """1 文の日本語テキスト → (アクセント付き読み, 音素列, ピッチ列)。"""
        yomi = self.yomi
        normalized = text_.substitute(text_.normalize(text), self.words)
        if len(normalized) > yomi["max_chars"]:
            raise TooLong(f"{len(normalized)} 文字")

        unk_char = self.chars["<unk>"]
        char_ids = np.array([[self.chars.get(c, unk_char) for c in normalized]], np.int64)
        memory, best = self.yomi_reader.run(None, {"chars": char_ids})
        best = best[0]

        # CTC デコード（空白 0 と連続重複を除去）
        fresh = (best != 0) & (best != np.concatenate(([0], best[:-1])))
        kana = "".join(yomi["tokens"][i] for i in best[fresh])
        moras = text_.split_moras(kana)
        if not moras:
            raise text_.NothingToRead("nothing to read")
        if len(moras) > yomi["accent_max_moras"]:
            raise TooLong(f"{len(moras)} モーラ")

        unk_mora = self.moras["<unk>"]
        mora_ids = np.array([[self.moras.get(m, unk_mora) for m in moras]], np.int64)
        fall, boundary, long_vowel = (
            v[0].tolist() for v in self.yomi_accent.run(None, {"moras": mora_ids, "memory": memory})
        )
        tokens = text_.assemble(moras, fall, boundary, yomi["boundaries"])
        symbols, pitch = text_.layer1(normalized, tokens, [bool(v) for v in long_vowel])
        return tokens, symbols, pitch

    def synthesize(self, *args, **options) -> np.ndarray:
        """音素列・ピッチ列 → 波形（1 文、float32）。"""
        return np.concatenate(list(self.synthesize_stream(*args, **options)))

    def synthesize_stream(
        self,
        symbols: list[str],
        pitch: list[int],
        voice: str,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        pitch_range: float = 1.0,
        seed: int = 0,
    ):
        """音素列・ピッチ列 → 波形ブロックを順に返す generator（1 文）。"""
        cfg = self.config
        if not 0.25 <= speed <= 4 or not math.isfinite(pitch_shift) or not 0 <= pitch_range <= 3:
            raise ValueError("speed は 0.25〜4、pitch_shift は有限値、pitch_range は 0〜3 で指定してください")

        devoiced = np.array(text_.devoice(symbols, pitch))
        if len(devoiced) > cfg["max_tokens"] - TOKEN_MARGIN:
            raise TooLong(f"{len(devoiced)} 音素")

        token_ids = np.array([[text_.SYMBOL_TO_ID[s] for s in devoiced]], np.int64)
        stress = np.array([pitch], np.int64)
        speaker = np.array([self.voices.index(voice)], np.int64)
        hidden, duration = self.tts_encoder.run(None, {"tokens": token_ids, "stress": stress, "voice": speaker})

        # 継続長（音素・BOS/EOS は 1 フレーム以上、ポーズ記号は予測された場合のみ）
        log_frames, pause = duration[0].T
        frames = np.maximum(np.round(np.expm1(np.clip(log_frames, 0, math.log1p(400))) / F32(speed)), 1).astype(np.int64)
        is_edge = np.isin(devoiced, (text_.BOS, text_.EOS))
        keep_mask = is_edge | np.isin(devoiced, text_.PHONES) | (pause > 0)
        frames[~keep_mask] = 0

        total_frames = int(frames.sum())
        if total_frames > cfg["max_frames"]:
            raise TooLong(f"{total_frames} フレーム")

        owner, position = _expand_positions(frames)
        vowel_mask = np.isin(devoiced, text_.VOWELS)[owner][None]
        prosody, harmonic, noise = self.tts_decoder.run(
            None,
            {
                "frames": hidden[:, owner],
                "position": position[None],
                "vowel": vowel_mask,
                "voice": speaker,
                "pitch_range": np.array([pitch_range], F32),
            },
        )

        f0 = np.clip(F32(cfg["pitch_reference_hz"]) * np.exp(prosody[0, :, 0] + F32(pitch_shift)), cfg["f0_min"], cfg["f0_max"])
        lead = int(frames[0]) if is_edge[0] else 0
        trail = int(frames[-1]) if is_edge[-1] else 0
        total_samples = total_frames * cfg["hop"]
        phase_depth = cfg["phase_noise"][speaker[0]]

        def blocks():
            offset = 0
            for wave in vocode(cfg, f0, harmonic[0], noise[0], seed, phase_depth):
                gain = _edge_gain(lead, trail, total_samples, cfg["hop"], offset, offset + len(wave))
                yield (wave * gain).astype(F32)
                offset += len(wave)

        return blocks()

    def speak(self, text: str, *args, **options) -> np.ndarray:
        """任意の長さのテキスト → 波形（ピークが 0.99 を超える場合は正規化）。"""
        wave = np.concatenate(list(self.speak_stream(text, *args, **options)))
        peak = float(np.abs(wave).max())
        return wave * F32(PEAK_AMPLITUDE / peak) if peak > PEAK_AMPLITUDE else wave

    def speak_stream(
        self,
        text: str,
        voice: str = "yamato",
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        pitch_range: float = 1.0,
        seed: int = 0,
    ):
        """任意の長さのテキスト → 波形ブロックを順に返す generator（長文は自動分割）。"""
        if voice not in self.voices:
            raise ValueError(f"voice は {', '.join(self.voices)} から選択してください: {voice!r}")

        stack = text_.sentences(text_.finished(text))[::-1]
        count = 0
        while stack:
            piece = stack.pop()
            try:
                _, symbols, pitch = self.read(piece)
                blocks = self.synthesize_stream(symbols, pitch, voice, speed, pitch_shift, pitch_range, seed + count)
            except text_.NothingToRead:
                continue
            except TooLong:
                parts = text_.shorter(piece)
                if not parts:
                    raise
                stack.extend(parts[::-1])
                continue
            count += 1
            yield from blocks

        if not count:
            raise text_.NothingToRead("読める文がありません")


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


def main():
    parser = argparse.ArgumentParser(description="chibi-tts を onnxruntime と numpy だけで動かす")
    parser.add_argument("text", help="合成する日本語テキスト")
    parser.add_argument("-o", "--output", type=Path, default=Path("out.wav"), help="出力 WAV パス")
    parser.add_argument("--models", type=Path, default=MODELS, help="モデルディレクトリ")
    parser.add_argument("--int8", action="store_const", const=MODELS_INT8, dest="models", help="int8 モデル（models_int8/）を使用")
    parser.add_argument("--voice", default="yamato", help="話者（yamato / mio）")
    parser.add_argument("--speed", type=float, default=1.0, help="話速（0.25〜4.0）")
    parser.add_argument("--pitch-shift", type=float, default=0.0, help="log F0 オフセット（0.058 で約半音）")
    parser.add_argument("--pitch-range", type=float, default=1.0, help="抑揚の倍率（0.0〜3.0）")
    parser.add_argument("--seed", type=int, default=0, help="乱数シード")
    parser.add_argument("--threads", type=int, default=0, help="スレッド数（0 = 自動）")
    parser.add_argument("--low-memory", action="store_true", help="空きメモリを即時返却（Linux glibc 専用）")
    parser.add_argument("--stream", action="store_true", help="波形を逐次書き出し（ピーク正規化なし）")
    args = parser.parse_args()

    tts = ChibiTTS(args.models, args.threads, args.low_memory)
    synth = tts.speak_stream if args.stream else tts.speak
    wave = synth(args.text, args.voice, args.speed, args.pitch_shift, args.pitch_range, args.seed)
    samples = write_wav(args.output, wave, tts.sample_rate)
    print(f"{args.output}: {samples / tts.sample_rate:.2f} s")


if __name__ == "__main__":
    main()
