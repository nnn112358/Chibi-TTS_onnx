# Author: @nnn112358
"""chibi_onnx の CLI エントリポイント。"""
import argparse
from pathlib import Path

from .engine import MODELS, MODELS_INT8, ChibiTTS
from .vocoder import write_wav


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
