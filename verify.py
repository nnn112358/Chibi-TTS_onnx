"""chibi_onnx.py と元の PyTorch 実装を突き合わせる（開発用。推論には要らない）。

  uv run --no-project --python 3.12 --with torch==2.12.0 --with numpy --with safetensors --with onnxruntime \
    python verify.py --repos /path/to/repos --weights /path/to/chibi-weights

--models models_int8 --int8 を付けると、PyTorch 側にも int8 の GGUF の値を読ませて、int8 版どうしで比べる（quantize_onnx.py を使うので
--with onnx も要る）。

読み（かな・アクセント・layer 1）は完全一致、波形は長さの一致と SNR を調べる。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

import chibi_onnx

TEXTS = [
    "今日はとてもいい天気ですね。", "駅の近くに新しいパン屋ができました。", "明日の会議は午後三時から始まります。",
    "窓を開けると、涼しい風が入ってきた。", "この本は図書館で借りることができます。", "冷たい水を一杯いただけますか？",
    "はい。", "え", "Thank you と言って、iPhoneでGoogleを開いた！", "重さは１．５kg、電圧は12kVです。「本当？」と彼は聞いた。",
    "東京特許許可局の局長は、今日急遽休暇を許可したそうです。\nそして、次の日も、また次の日も、誰も来なかった……",
    "長い文章では、" + "季節が変わるたびに、山の色も川の音も少しずつ違って見えるので、" * 7 + "毎年来ても飽きません。",
]
OPTIONS = [{}, {"speed": 1.4, "pitch_shift": 0.1, "pitch_range": 1.5, "seed": 7}, {"speed": 0.7, "pitch_range": 0.0, "seed": 3}]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repos", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--voice", choices=("yamato", "mio"), help="片方の声だけ調べる（並列に走らせるとき）")
    p.add_argument("--models", type=Path, default=chibi_onnx.MODELS)
    p.add_argument("--int8", action="store_true")
    a = p.parse_args()
    sys.path[:0] = [str(a.repos / "chibi-tts/src"), str(a.repos / "chibi-yomi/src")]
    from chibi_tts.infer import load, speak
    from chibi_tts.text import finished, reader, sentences
    for n in (16, 17, 31, 256, 1000, 4099):
        for seed in (0, 104729):
            ref = torch.randn(n, generator=torch.Generator().manual_seed(seed)).numpy()
            assert np.abs(ref - chibi_onnx.torch_randn(seed, n)).max() < 1e-4, ("randn", n, seed)
    model, yomi = load(a.weights / "tts"), reader(a.weights / "yomi", a.weights / "yomi/words.tsv")
    if a.int8:
        from quantize_onnx import dequantize, read_gguf
        for kind, module in (("tts", model), ("yomi", yomi.model)):
            state = module.state_dict()
            for name, t in read_gguf(a.weights / kind / f"chibi-runtime/chibi-{kind}-int8.gguf").items():
                value, shape = torch.from_numpy(dequantize(t).copy()), state[name].shape
                if len(shape) == 3 and value.ndim == 2 and shape[1] > 1:      # 畳み込みは [出力, タップ × 入力] で入っている
                    value = value.reshape(shape[0], shape[2], shape[1]).transpose(1, 2)
                state[name] = value.reshape(shape)
            module.load_state_dict(state)
    torch.set_num_threads(4)
    tts = chibi_onnx.ChibiTTS(a.models, threads=4)
    worst, failed = np.inf, 0
    for text in TEXTS:
        for s in sentences(finished(text)):
            if len(s) <= 512:
                r, mine = yomi.read(s), tts.read(s)
                if mine != (r.tokens, r.symbols, r.pitch):
                    failed += 1
                    print("読みが違う:", s, r.tokens, mine[0])
        for voice in [a.voice] if a.voice else tts.voices:
            for o in OPTIONS:
                ref = speak(model, yomi, text, voice, **o)[0].numpy()
                wave = tts.speak(text, voice, **o)
                if len(ref) != len(wave):
                    failed += 1
                    print("長さが違う:", text[:20], voice, o, len(ref), len(wave))
                    continue
                snr = 10 * np.log10(np.sum(ref.astype(float) ** 2) / max(np.sum((ref.astype(float) - wave) ** 2), 1e-20))
                worst = min(worst, snr)
                print(f"{snr:6.1f} dB  最大差 {np.abs(ref - wave).max():.1e}  {len(wave) / tts.sample_rate:6.2f} s  {voice} {o} {text[:16]!r}")
    print(f"不一致 {failed} 件、SNR の最小 {worst:.1f} dB")
    return 1 if failed or worst < 40 else 0


if __name__ == "__main__":
    raise SystemExit(main())
