# Author: @nnn112358
"""chibi_onnx.py の推論速度と最大 RSS を測定する（標準 6 文、予熱 1 回 + 5 回の中央値）。

  uv run --no-project --with onnxruntime --with numpy python tools/bench.py
  uv run --no-project --with onnxruntime --with numpy python tools/bench.py --int8
"""
import os

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import chibi_onnx  # noqa: E402

TEXTS = [
    "今日はとてもいい天気ですね。",
    "駅の近くに新しいパン屋ができました。",
    "明日の会議は午後三時から始まります。",
    "窓を開けると、涼しい風が入ってきた。",
    "この本は図書館で借りることができます。",
    "冷たい水を一杯いただけますか？",
]


def _median_time(fn, repeat: int):
    result = fn()  # 予熱 1 回
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), result


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main():
    parser = argparse.ArgumentParser(description="chibi_onnx.py の推論速度・RSS ベンチマーク")
    parser.add_argument("--models", type=Path, default=None, help="モデルディレクトリ（未指定時は fp32 / --int8）")
    parser.add_argument("--int8", action="store_true", help="models_int8/ を使用")
    parser.add_argument("--threads", type=int, default=1, help="推論スレッド数")
    parser.add_argument("--repeat", type=int, default=5, help="各文の繰り返し回数")
    parser.add_argument("--voice", default="yamato", help="話者（yamato / mio）")
    parser.add_argument("--json", type=Path, help="結果を保存する JSON パス")
    args = parser.parse_args()

    models_dir = args.models or (chibi_onnx.MODELS_INT8 if args.int8 else chibi_onnx.MODELS)
    t0 = time.perf_counter()
    tts = chibi_onnx.ChibiTTS(models_dir, args.threads)
    load_s = time.perf_counter() - t0

    orig_vocode = chibi_onnx.vocoder.vocode
    vocoder_times: list[float] = []

    def timed_vocode(*vargs):
        gen = orig_vocode(*vargs)
        elapsed = 0.0
        while True:
            ts = time.perf_counter()
            chunk = next(gen, None)
            elapsed += time.perf_counter() - ts
            if chunk is None:
                break
            yield chunk
        vocoder_times.append(elapsed)

    chibi_onnx.vocoder.vocode = timed_vocode

    rows = []
    for text in TEXTS:
        g2p_s, (reading, symbols, pitch) = _median_time(lambda: tts.read(text), args.repeat)
        vocoder_times.clear()
        synth_s, wave = _median_time(lambda: tts.synthesize(symbols, pitch, args.voice), args.repeat)
        rows.append({
            "text": text,
            "reading": reading,
            "audio_s": len(wave) / tts.sample_rate,
            "time_s": synth_s,
            "vocoder_s": statistics.median(vocoder_times[1:]),
            "g2p_s": g2p_s,
        })

    audio_s = sum(r["audio_s"] for r in rows)
    time_s = sum(r["time_s"] for r in rows)
    vocoder_s = sum(r["vocoder_s"] for r in rows)
    yomi_s = sum(r["g2p_s"] for r in rows)
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    result = {
        "model": "chibi_onnx_int8" if args.int8 else "chibi_onnx",
        "cpu": _cpu_name(),
        "threads": args.threads,
        "repeat": args.repeat,
        "voice": args.voice,
        "runtime": f"onnxruntime {ort.__version__} + numpy {np.__version__}",
        "audio_s": audio_s,
        "time_s": time_s,
        "vocoder_time_s": vocoder_s,
        "yomi_time_s": yomi_s,
        "rtf": time_s / audio_s,
        "xrt": audio_s / time_s,
        "xrt_with_yomi": audio_s / (time_s + yomi_s),
        "load_s": load_s,
        "peak_rss_mb": peak_rss_mb,
        "sentences": rows,
    }

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"{result['runtime']} ({args.voice}, {args.threads} thread): "
        f"音声 {audio_s:.2f} s を {time_s * 1e3:.0f} ms（ボコーダ {vocoder_s * 1e3:.0f} ms）= {result['xrt']:.0f}×, "
        f"読み {yomi_s * 1e3:.0f} ms 込み {result['xrt_with_yomi']:.0f}×, "
        f"読み込み {load_s:.2f} s, 最大 RSS {peak_rss_mb:.0f} MiB"
    )


if __name__ == "__main__":
    main()
