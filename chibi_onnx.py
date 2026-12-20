"""chibi-tts（日本語 TTS, 24 kHz）を onnxruntime と numpy だけで動かす。

  uv run --no-project --with onnxruntime --with numpy python chibi_onnx.py "今日はとてもいい天気ですね。" -o out.wav

    tts = ChibiTTS()                    # int8 版は ChibiTTS(MODELS_INT8)
    wave = tts.speak("おはようございます。", voice="yamato")     # float32, tts.sample_rate

    for block in tts.speak_stream("…"): ...                   # できた所から順に受け取る（1 回 0.7 s 以下）

流れ: 文 → [yomi_reader] かな → [yomi_accent] アクセント → layer 1（音素とピッチ）→ 無声化
      → [tts_encoder] 長さ → フレームに展開 → [tts_decoder] F0 とフィルタ係数 → パルス列と雑音にフィルタ（numpy の FFT）→ 波形
[ ] が ONNX。注意は 64 行ずつ、波形は 64 フレームずつ計算するので、作業領域は文の長さの 2 乗では増えない。
乱数も torch.randn と同じ列を作るので、同じ seed なら PyTorch 版と同じ波形になる（float32 の丸めの差を除く）。

元の実装: https://github.com/simulacra-inc/chibi-tts, https://github.com/simulacra-inc/chibi-yomi （Apache License 2.0）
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
MODELS = Path(__file__).resolve().parent / "models"
MODELS_INT8 = MODELS.with_name("models_int8")      # quantize_onnx.py で作る
PEAK = 0.99
TOKEN_MARGIN = 12


class TooLong(ValueError):
    """1 回で合成できる長さを超えた（speak が文を切り直す）。"""


# ---------------------------------------------------------------- 乱数（torch.randn と同じ列）
def box_muller(uniform):
    u = uniform.reshape(-1, 2, 8)
    radius, theta = np.sqrt(-2 * np.log(1 - u[:, 0])), F32(2 * math.pi) * u[:, 1]
    return np.stack((radius * np.cos(theta), radius * np.sin(theta)), 1).reshape(-1)


class Randn:
    """torch.randn(size, generator=Generator().manual_seed(seed)) と同じ列を、前から少しずつ取り出す。16 要素以上のときの作り方
    （MT19937 の下位 24 bit → 16 個ずつ Box-Muller、端数は最後の 16 個を引き直す）だけを写した。"""

    def __init__(self, seed, size):
        assert size >= 16
        self.state, self.tail, self.body = np.random.RandomState(seed), size % 16, size - size % 16
        self.ready = np.empty(0, F32)

    def uniform(self, n):
        return (np.frombuffer(self.state.bytes(4 * n), "<u4") & 0xFFFFFF).astype(F32) * F32(2.0 ** -24)

    def read(self, n):
        short = n - len(self.ready)
        if short > 0:
            count = -(-short // 16) * 16
            last = self.body - count < 16
            count = self.body if last else count
            self.body -= count
            fresh = [self.ready, box_muller(self.uniform(count))]
            if last and self.tail:
                self.uniform(self.tail)
                fresh.append(np.empty(self.tail, F32))
            self.ready = np.concatenate(fresh)
            if last and self.tail:
                self.ready[-16:] = box_muller(self.uniform(16))
        out, self.ready = self.ready[:n], self.ready[n:]
        return out


def torch_randn(seed, *shape):
    return Randn(seed, math.prod(shape)).read(math.prod(shape)).reshape(shape)


# ---------------------------------------------------------------- ボコーダ（source-filter）
# sanoTTS の ESP32 版と同じ考え方で、文全体のスペクトルを持たずに BLOCK フレームずつ計算し、できた波形から順に渡す。
# 区切りをまたぐもの（パルスの位相、乱数の列、窓の重なり）だけを次へ持ち越すので、波形は BLOCK の大きさに依らない。
BLOCK = 64


def hann(n):
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(F32)


def lifter(size, first):
    scale = 1 / (1 + np.arange(first, first + size, dtype=F32) / 4)
    if first == 0:
        scale[0] = 2
    return scale


def cepstrum_response(causal, anticausal, fft):
    """ケプストラム → 周波数応答 exp(FFT(c))。因果の係数は最小位相、反因果の係数は最大位相の成分になる。"""
    buffer = np.zeros((len(causal), fft), F32)
    buffer[:, :causal.shape[1]] = causal
    if anticausal is not None:
        buffer[:, fft - anticausal.shape[1]:] = anticausal[:, ::-1]
    spectrum = np.fft.rfft(buffer)
    return np.exp(np.clip(spectrum.real, -14, 6) + 1j * spectrum.imag)


def overlap_add(frames, hop):
    """窓長 = 4 hop のフレームの重ね合わせ。"""
    parts = frames.reshape(len(frames), 4, hop)
    out = np.zeros((len(frames) + 3, hop), F32)
    for j in range(4):
        out[j:j + len(frames)] += parts[:, j]
    return out.reshape(-1)


class Filter:
    """STFT に応答を掛けて戻す（torch.stft / istft の center=True、ゼロ詰めと同じ）のを、前から少しずつ行う。"""

    def __init__(self, fft, hop, samples):
        self.fft, self.hop, self.window, self.left = fft, hop, hann(fft), samples
        self.source = np.zeros(fft // 2, F32)      # まだ使う入力
        self.shaped = np.zeros((3, fft), F32)      # 次の区切りに重なる直前の 3 フレームと、その窓の 2 乗
        self.weight = np.zeros((3, fft), F32)
        self.skip, self.at = fft // 2, 0

    def push(self, source, respond, end=False):
        """入力の続き → 確定した出力の続き。respond(a, b) はサブフレーム a〜b の応答を返す（前から順に呼ぶ）。"""
        self.source = np.concatenate((self.source, source, np.zeros(self.fft if end else 0, F32)))
        count = max((len(self.source) - self.fft) // self.hop + 1, 0)
        if not count:
            return np.empty(0, F32)
        segments = np.lib.stride_tricks.sliding_window_view(self.source, self.fft)[::self.hop][:count]
        shaped = np.fft.irfft(np.fft.rfft(segments * self.window) * respond(self.at, self.at + count), self.fft).astype(F32) * self.window
        self.at += count
        self.source = self.source[count * self.hop:]
        self.shaped = np.concatenate((self.shaped, shaped))
        self.weight = np.concatenate((self.weight, np.broadcast_to(self.window * self.window, shaped.shape)))
        done = slice(3 * self.hop + self.skip, (3 + count) * self.hop)
        out = overlap_add(self.shaped, self.hop)[done] / overlap_add(self.weight, self.hop)[done]
        self.skip = max(self.skip - count * self.hop, 0)
        self.shaped, self.weight = self.shaped[-3:].copy(), self.weight[-3:].copy()
        out = out[:self.left]
        self.left -= len(out)
        return out


def pulse_train(f0, following, phase, sample_rate, hop, limit):
    """帯域制限パルス列: limit × 標本化周波数までの全倍音の和を閉じた式で作る（平均パワー 1）。
    following は f0 の次のフレームの値、phase はここまでの位相（2^24 分の 1 周の整数）。→ (波形, 次の phase)"""
    knots = np.log(np.maximum(np.append(f0, following), 1)).astype(F32)
    ramp = np.arange(hop, dtype=F32) / hop
    frequency = np.exp(knots[:-1, None] * (1 - ramp) + knots[1:, None] * ramp)
    # 位相はフレームごとに float32 に丸め、フレーム間は整数で持ち越す（元の実装と同じ丸め。torch の cumsum は倍精度で足す）
    within = np.cumsum(frequency / F32(sample_rate), axis=1, dtype=np.float64).astype(F32)
    cycles = within[:, -1]
    steps = np.round((cycles - np.floor(cycles)) * (1 << 24)).astype(np.int64)
    total = phase + np.cumsum(steps)
    start = ((total - steps) % (1 << 24)).astype(F32) / F32(1 << 24)
    cycles = (within + start[:, None]).reshape(-1)
    theta = F32(2 * math.pi) * (cycles - np.floor(cycles))
    harmonics = np.maximum(F32(limit * sample_rate) / frequency.reshape(-1), 1)
    whole = np.floor(harmonics)
    denominator = 2 * np.sin(theta / 2)
    tiny = np.abs(denominator) < 1e-6
    core = np.where(tiny, whole, np.sin((whole + F32(0.5)) * theta) / np.where(tiny, F32(1), denominator) - F32(0.5))
    return (core + (harmonics - whole) * np.cos((whole + 1) * theta)) * np.sqrt(2 / harmonics), int(total[-1]) % (1 << 24)


class PhaseField:
    """調波フィルタの位相の揺らぎ [サブフレーム, 周波数] を前から順に作る（声ごとの深さ。yamato だけが使う）。"""

    def __init__(self, c, steps, seed, depth):
        self.width, self.bins = 2 * c["phase_noise_smooth"] + 1, c["synth_fft"] // 2 + 1
        self.random = Randn(seed + 104729, (steps + self.width - 1) * self.bins)
        self.white = self.random.read((self.width - 1) * self.bins).reshape(-1, self.bins)      # 平滑化で次と重なる行
        kernel = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(1, self.width + 1) / (self.width + 2))
        self.kernel = (kernel / np.linalg.norm(kernel)).astype(F32)
        hz = np.arange(self.bins, dtype=F32) * F32(c["sample_rate"] / c["synth_fft"])
        ramp = np.clip((hz - c["phase_noise_start"]) / (c["phase_noise_full"] - c["phase_noise_start"]), 0, 1)
        self.depth, self.ramp = F32(depth), ramp.astype(F32)

    def read(self, count):
        white = np.concatenate((self.white, self.random.read(count * self.bins).reshape(count, self.bins)))
        self.white = white[count:].copy()
        return sum(w * white[j:j + count] for j, w in enumerate(self.kernel)) * self.depth * self.ramp


def vocode(c, f0, h, n, seed, phase_depth, block=None):
    """F0 [T] と、調波 [T, 80+16+2]・雑音 [T, 32+4] のフィルタ係数 → 波形 [T*hop] を前から順に（generator）。"""
    block = block or BLOCK
    frames, hop, causal, anti = len(f0), c["hop"], c["cep_causal"], c["cep_anti"]
    h_steps, n_steps = hop // c["synth_hop"], hop // c["noise_hop"]
    h_lifter, n_lifter = np.concatenate((lifter(causal, 0), lifter(anti, 1))), lifter(c["noise_cep"], 0)
    h_gain, n_gain = h[:, causal + anti:].reshape(-1), n[:, c["noise_cep"]:].reshape(-1)
    field = PhaseField(c, h_steps * frames + 3, seed, phase_depth) if phase_depth > 0 else None

    def harmonic_response(a, b):      # 包絡は隣のフレームとの間を補間し、ゲインはサブフレームごと
        sub = np.minimum(np.arange(a, b), h_steps * frames - 1)      # 末尾の 3 つは最後の繰り返し（窓の裾の分）
        here, following = sub // h_steps, np.minimum((sub + 1) // h_steps, frames - 1)
        envelope = F32(0.5) * (h[here, :causal + anti] + h[following, :causal + anti]) * h_lifter
        envelope[:, 0] += h_gain[sub]
        response = cepstrum_response(envelope[:, :causal], envelope[:, causal:], c["synth_fft"])
        return response if field is None else response * np.exp(1j * field.read(b - a))

    def noise_response(a, b):         # 包絡はフレームごと、ゲインは 1 フレームに 4 つ
        sub = np.minimum(np.arange(a, b), n_steps * frames - 1)
        envelope = n[sub // n_steps, :c["noise_cep"]] * n_lifter
        envelope[:, 0] += n_gain[sub]
        return cepstrum_response(envelope, None, c["noise_fft"])

    harmonic, noise = Filter(c["synth_fft"], c["synth_hop"], frames * hop), Filter(c["noise_fft"], c["noise_hop"], frames * hop)
    random, phase = Randn(seed, frames * hop), 0
    ready = [np.empty(0, F32), np.empty(0, F32)]      # 2 つの枝は確定する位置が少し違うので、そろった分だけ足して渡す
    for a in range(0, frames, block):
        b = min(a + block, frames)
        pulses, phase = pulse_train(f0[a:b], f0[min(b, frames - 1)], phase, c["sample_rate"], hop, c["harmonic_limit"])
        ready[0] = np.concatenate((ready[0], harmonic.push(pulses, harmonic_response, b == frames)))
        ready[1] = np.concatenate((ready[1], noise.push(random.read((b - a) * hop), noise_response, b == frames)))
        size = min(map(len, ready))
        yield ready[0][:size] + ready[1][:size]
        ready = [x[size:].copy() for x in ready]


def edge_gain(lead, trail, samples, hop, start, stop):
    """文頭と文末の無音区間を消すゲインの start〜stop 番目（各区間の 1/4 が無音、次の 1/4 が余弦の立ち上がり）。"""
    position = np.arange(start, stop, dtype=F32)
    lead, trail = lead * hop / 4, trail * hop / 4
    up = (position - lead) / max(lead, 1) if lead > 0 else np.ones(stop - start, F32)
    down = (samples - trail - position) / max(trail, 1) if trail > 0 else samples - position
    rise = lambda x: 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))  # noqa: E731
    return (rise(up) * rise(down)).astype(F32)


# ---------------------------------------------------------------- 本体
class ChibiTTS:
    def __init__(self, models=MODELS, threads=0, low_memory=False):
        """low_memory は、空いたメモリをすぐ OS に返す（Linux の glibc だけ。長い文で約 4 割遅くなる。プロセス全体に効く）。"""
        if low_memory:
            try:
                ctypes.CDLL(None).mallopt(-3, 1 << 20)      # M_MMAP_THRESHOLD = 1 MiB
            except (AttributeError, OSError, TypeError):
                pass
        models = Path(models)
        config = json.loads((models / "config.json").read_text(encoding="utf-8"))
        self.config, self.yomi = config["tts"], config["yomi"]
        if tuple(self.config["symbols"]) != text_.SYMBOLS:
            raise ValueError("config.json の記号表が chibi_text.py と違う")
        self.voices, self.sample_rate = self.config["voices"], self.config["sample_rate"]
        self.chars = {c: i for i, c in enumerate(self.yomi["chars"])}
        self.moras = {m: i for i, m in enumerate(self.yomi["moras"])}
        self.words = dict(line.split("\t") for line in (models / "words.tsv").read_text(encoding="utf-8").splitlines()[1:])
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads      # 0 は onnxruntime に任せる
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False        # 作業領域を抱え込まず、使い終わるたびに返す
        options.enable_mem_reuse = False
        self.yomi_reader, self.yomi_accent, self.tts_encoder, self.tts_decoder = (
            ort.InferenceSession(str(models / f"{name}.onnx"), options, providers=["CPUExecutionProvider"])
            for name in ("yomi_reader", "yomi_accent", "tts_encoder", "tts_decoder"))

    def read(self, text):
        """1 文 → (読み, layer 1 の音素, ピッチ)。読みの例: キョ'ウワ/トテモ/イイ/テ'ンキデスネ"""
        y = self.yomi
        text = text_.substitute(text_.normalize(text), self.words)
        if len(text) > y["max_chars"]:
            raise TooLong(f"{len(text)} 文字")
        ids = np.array([[self.chars.get(c, self.chars["<unk>"]) for c in text]], np.int64)
        memory, best = self.yomi_reader.run(None, {"chars": ids})
        best = best[0]
        fresh = (best != 0) & (best != np.concatenate(([0], best[:-1])))      # CTC: 空白と繰り返しを除く
        moras = text_.split_moras("".join(y["tokens"][i] for i in best[fresh]))
        if not moras:
            raise text_.NothingToRead("nothing to read")
        if len(moras) > y["accent_max_moras"]:
            raise TooLong(f"{len(moras)} モーラ")
        mora_ids = np.array([[self.moras.get(m, self.moras["<unk>"]) for m in moras]], np.int64)
        fall, boundary, long = (v[0].tolist() for v in self.yomi_accent.run(None, {"moras": mora_ids, "memory": memory}))
        tokens = text_.assemble(moras, fall, boundary, y["boundaries"])
        return tokens, *text_.layer1(text, tokens, [bool(v) for v in long])

    def synthesize(self, *args, **options):
        """layer 1 → 波形（1 文）。"""
        return np.concatenate(list(self.synthesize_stream(*args, **options)))

    def synthesize_stream(self, symbols, pitch, voice, speed=1.0, pitch_shift=0.0, pitch_range=1.0, seed=0):
        """layer 1 → 波形（1 文）の generator。ニューラルネットはここで文全体に対して動かし、波形は BLOCK フレームずつ作る。"""
        c = self.config
        if not 0.25 <= speed <= 4 or not math.isfinite(pitch_shift) or not 0 <= pitch_range <= 3:
            raise ValueError("speed は 0.25〜4、pitch_shift は有限、pitch_range は 0〜3")
        symbols = np.array(text_.devoice(symbols, pitch))
        if len(symbols) > c["max_tokens"] - TOKEN_MARGIN:
            raise TooLong(f"{len(symbols)} 音素")
        ids = np.array([[text_.SYMBOL_TO_ID[s] for s in symbols]], np.int64)
        speaker = np.array([self.voices.index(voice)], np.int64)
        hidden, duration = self.tts_encoder.run(None, {"tokens": ids, "stress": np.array([pitch], np.int64), "voice": speaker})

        # 長さ。音素と文頭・文末は必ず 1 フレーム以上、ポーズ類は「ある」と予測されたときだけ
        log_frames, pause = duration[0].T
        frames = np.maximum(np.round(np.expm1(np.clip(log_frames, 0, math.log1p(400))) / F32(speed)), 1).astype(np.int64)
        edge = np.isin(symbols, (text_.BOS, text_.EOS))
        frames[~(edge | np.isin(symbols, text_.PHONES) | (pause > 0))] = 0
        total = int(frames.sum())
        if total > c["max_frames"]:
            raise TooLong(f"{total} フレーム")

        # フレームに展開し、音素の中での位置を添える
        owner = np.repeat(np.arange(len(symbols)), frames)
        owned = frames[owner].astype(F32)
        offset = (np.arange(total) - (np.cumsum(frames) - frames)[owner]).astype(F32)
        relative = (offset + F32(0.5)) / owned
        position = np.stack((relative, 1 - relative, np.log1p(owned) / 4), -1)
        prosody, harmonic, noise = self.tts_decoder.run(None, {
            "frames": hidden[:, owner], "position": position[None], "vowel": np.isin(symbols, text_.VOWELS)[owner][None],
            "voice": speaker, "pitch_range": np.array([pitch_range], F32)})

        f0 = np.clip(F32(c["pitch_reference_hz"]) * np.exp(prosody[0, :, 0] + F32(pitch_shift)), c["f0_min"], c["f0_max"])
        lead, trail = (int(frames[i]) if edge[i] else 0 for i in (0, -1))

        def blocks():
            at = 0
            for wave in vocode(c, f0, harmonic[0], noise[0], seed, c["phase_noise"][speaker[0]]):
                yield (wave * edge_gain(lead, trail, total * c["hop"], c["hop"], at, at + len(wave))).astype(F32)
                at += len(wave)
        return blocks()

    def speak(self, text, *args, **options):
        """任意の長さの文章 → 波形。引数は speak_stream と同じ。最大値が 0.99 を超えたら全体を下げる。"""
        wave = np.concatenate(list(self.speak_stream(text, *args, **options)))
        loudest = float(np.abs(wave).max())
        return wave * F32(PEAK / loudest) if loudest > PEAK else wave

    def speak_stream(self, text, voice="yamato", speed=1.0, pitch_shift=0.0, pitch_range=1.0, seed=0):
        """任意の長さの文章 → 波形の断片を順に渡す generator。文ごとに合成する（n 番目の文の seed は seed + n）。長すぎる文は
        読点などで切り直す。全体の最大値が先に分からないので音量はそろえず、±1 を超えることがある。"""
        if voice not in self.voices:
            raise ValueError(f"voice は {', '.join(self.voices)} のどれか: {voice!r}")
        pieces, count = text_.sentences(text_.finished(text))[::-1], 0
        while pieces:
            piece = pieces.pop()
            try:
                _, symbols, pitch = self.read(piece)
                blocks = self.synthesize_stream(symbols, pitch, voice, speed, pitch_shift, pitch_range, seed + count)
            except text_.NothingToRead:
                continue
            except TooLong:
                parts = text_.shorter(piece)
                if not parts:
                    raise
                pieces += parts[::-1]
                continue
            count += 1
            yield from blocks
        if not count:
            raise text_.NothingToRead("読める文がない")


def write_wav(path, blocks, sample_rate):
    """波形、または波形の断片の列を 16 bit の WAV に書く。→ 標本の数"""
    count = 0
    with wavfile.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        for wave in [blocks] if isinstance(blocks, np.ndarray) else blocks:
            f.writeframes(np.round(np.clip(wave, -1, 1) * 32767).astype("<i2").tobytes())
            count += len(wave)
    return count


def main():
    p = argparse.ArgumentParser(description="chibi-tts を onnxruntime と numpy だけで動かす")
    p.add_argument("text")
    p.add_argument("-o", "--output", type=Path, default=Path("out.wav"))
    p.add_argument("--models", type=Path, default=MODELS)
    p.add_argument("--int8", action="store_const", const=MODELS_INT8, dest="models", help="int8 のモデル（models_int8/）を使う")
    p.add_argument("--voice", default="yamato", help="yamato / mio")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--pitch-shift", type=float, default=0.0, help="log F0 に足す値（0.058 で約半音）")
    p.add_argument("--pitch-range", type=float, default=1.0, help="抑揚の倍率")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--low-memory", action="store_true", help="さらにメモリを減らす（長い文で遅くなる。Linux の glibc だけ）")
    p.add_argument("--stream", action="store_true", help="できた所から順に書く（音量をそろえず、波形全体を持たない）")
    a = p.parse_args()
    tts = ChibiTTS(a.models, a.threads, a.low_memory)
    wave = (tts.speak_stream if a.stream else tts.speak)(a.text, a.voice, a.speed, a.pitch_shift, a.pitch_range, a.seed)
    samples = write_wav(a.output, wave, tts.sample_rate)
    print(f"{a.output}: {samples / tts.sample_rate:.2f} s")


if __name__ == "__main__":
    main()
