# Author: @nnn112358
"""chibi_onnx.py と公式 PyTorch 実装の読み・波形一致を検証する（開発用）。

  uv run --no-project --python 3.12 \\
    --with torch==2.12.0 --with numpy --with safetensors --with onnxruntime \\
    python tools/verify.py --repos /path/to/repos --weights /path/to/chibi-weights

int8 版を検証する場合は `--models models_int8 --int8`（および `--with onnx`）を付ける。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]

import chibi_onnx  # noqa: E402

TEXTS = [
    "今日はとてもいい天気ですね。",
    "駅の近くに新しいパン屋ができました。",
    "明日の会議は午後三時から始まります。",
    "窓を開けると、涼しい風が入ってきた。",
    "この本は図書館で借りることができます。",
    "冷たい水を一杯いただけますか？",
    "はい。",
    "え",
    "Thank you と言って、iPhoneでGoogleを開いた！",
    "重さは１．５kg、電圧は12kVです。「本当？」と彼は聞いた。",
    "東京特許許可局の局長は、今日急遽休暇を許可したそうです。\nそして、次の日も、また次の日も、誰も来なかった……",
    "長い文章では、" + "季節が変わるたびに、山の色も川の音も少しずつ違って見えるので、" * 7 + "毎年来ても飽きません。",
]
OPTIONS = [
    {},
    {"speed": 1.4, "pitch_shift": 0.1, "pitch_range": 1.5, "seed": 7},
    {"speed": 0.7, "pitch_range": 0.0, "seed": 3},
]


def _check_randn():
    for n in (16, 17, 31, 256, 1000, 4099):
        for seed in (0, 104729):
            ref = torch.randn(n, generator=torch.Generator().manual_seed(seed)).numpy()
            assert np.abs(ref - chibi_onnx.torch_randn(seed, n)).max() < 1e-4, ("randn", n, seed)


def _load_int8_into_torch(weights: Path, tts_model, yomi_model):
    from tools.quantize_onnx import dequantize, read_gguf

    for kind, module in (("tts", tts_model), ("yomi", yomi_model)):
        state = module.state_dict()
        gguf = weights / kind / f"chibi-runtime/chibi-{kind}-int8.gguf"
        for name, tensor in read_gguf(gguf).items():
            value = torch.from_numpy(dequantize(tensor).copy())
            shape = state[name].shape
            if len(shape) == 3 and value.ndim == 2 and shape[1] > 1:
                value = value.reshape(shape[0], shape[2], shape[1]).transpose(1, 2)
            state[name] = value.reshape(shape)
        module.load_state_dict(state)


def main() -> int:
    parser = argparse.ArgumentParser(description="chibi_onnx.py と PyTorch 実装の読み・波形一致を検証")
    parser.add_argument("--repos", type=Path, required=True, help="chibi-tts / chibi-yomi の clone 先")
    parser.add_argument("--weights", type=Path, required=True, help="公式重みディレクトリ")
    parser.add_argument("--models", type=Path, default=chibi_onnx.MODELS, help="検証対象の ONNX モデルディレクトリ")
    parser.add_argument("--voice", choices=("yamato", "mio"), help="片方の声のみ検証")
    parser.add_argument("--int8", action="store_true", help="PyTorch 側にも公式 int8 GGUF を読み込んで比較")
    args = parser.parse_args()

    sys.path[:0] = [str(args.repos / "chibi-tts/src"), str(args.repos / "chibi-yomi/src")]
    from chibi_tts.infer import load, speak
    from chibi_tts.text import finished, reader, sentences

    _check_randn()
    model = load(args.weights / "tts")
    yomi = reader(args.weights / "yomi", args.weights / "yomi/words.tsv")
    if args.int8:
        _load_int8_into_torch(args.weights, model, yomi.model)

    torch.set_num_threads(4)
    tts = chibi_onnx.ChibiTTS(args.models, threads=4)

    worst_snr = np.inf
    failed = 0
    for text in TEXTS:
        for sent in sentences(finished(text)):
            if len(sent) <= 512:
                ref_read = yomi.read(sent)
                got_read = tts.read(sent)
                if got_read != (ref_read.tokens, ref_read.symbols, ref_read.pitch):
                    failed += 1
                    print("読み不一致:", sent, ref_read.tokens, got_read[0])

        for voice in [args.voice] if args.voice else tts.voices:
            for opts in OPTIONS:
                ref = speak(model, yomi, text, voice, **opts)[0].numpy()
                wave = tts.speak(text, voice, **opts)
                if len(ref) != len(wave):
                    failed += 1
                    print("長さ不一致:", text[:20], voice, opts, len(ref), len(wave))
                    continue

                ref64 = ref.astype(np.float64)
                snr = 10 * np.log10(np.sum(ref64**2) / max(np.sum((ref64 - wave) ** 2), 1e-20))
                worst_snr = min(worst_snr, snr)
                max_diff = float(np.abs(ref - wave).max())
                print(f"{snr:6.1f} dB  max_diff={max_diff:.1e}  {len(wave) / tts.sample_rate:6.2f} s  {voice} {opts} {text[:16]!r}")

    print(f"不一致 {failed} 件、最小 SNR {worst_snr:.1f} dB")
    return 1 if failed or worst_snr < 40 else 0


if __name__ == "__main__":
    raise SystemExit(main())
