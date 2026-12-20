"""chibi_onnx.py の速さを測る（1 スレッド、6 文、予熱 1 回 + 5 回の中央値。docs/small_tts_benchmark.md と同じ条件）。

  uv run --no-project --python 3.12 --with onnxruntime --with numpy python bench.py --json docs/bench_chibi_onnx.json
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

import chibi_onnx  # noqa: E402

TEXTS = ["今日はとてもいい天気ですね。", "駅の近くに新しいパン屋ができました。", "明日の会議は午後三時から始まります。",
         "窓を開けると、涼しい風が入ってきた。", "この本は図書館で借りることができます。", "冷たい水を一杯いただけますか？"]


def timeit(fn, repeat):
    out, ts = fn(), []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts), out


def cpu_name():
    try:
        return next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--voice", default="yamato")
    p.add_argument("--json", type=Path)
    p.add_argument("--int8", action="store_true")
    a = p.parse_args()
    t = time.perf_counter()
    tts = chibi_onnx.ChibiTTS(chibi_onnx.MODELS_INT8 if a.int8 else chibi_onnx.MODELS, a.threads)
    load = time.perf_counter() - t
    inner, spent = chibi_onnx.vocode, []

    def vocode(*args):
        blocks, total = inner(*args), 0
        while True:
            t = time.perf_counter()
            out = next(blocks, None)
            total += time.perf_counter() - t
            if out is None:
                break
            yield out
        spent.append(total)
    chibi_onnx.vocode = vocode
    rows = []
    for text in TEXTS:
        g2p, (reading, symbols, pitch) = timeit(lambda: tts.read(text), a.repeat)
        spent.clear()
        dt, wave = timeit(lambda: tts.synthesize(symbols, pitch, a.voice), a.repeat)
        rows.append({"text": text, "reading": reading, "audio_s": len(wave) / tts.sample_rate, "time_s": dt,
                     "vocoder_s": statistics.median(spent[1:]), "g2p_s": g2p})
    audio, total, vocoder, yomi = (sum(r[k] for r in rows) for k in ("audio_s", "time_s", "vocoder_s", "g2p_s"))
    result = {"model": "chibi_onnx_int8" if a.int8 else "chibi_onnx", "cpu": cpu_name(), "threads": a.threads, "repeat": a.repeat, "voice": a.voice,
              "runtime": f"onnxruntime {ort.__version__} + numpy {np.__version__}", "sentences": rows, "audio_s": audio, "time_s": total,
              "vocoder_time_s": vocoder, "yomi_time_s": yomi, "rtf": total / audio, "xrt": audio / total,
              "xrt_with_yomi": audio / (total + yomi), "load_s": load,
              "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{result['runtime']}, {a.voice}, {a.threads} スレッド: 音声 {audio:.2f} s を {total * 1e3:.0f} ms（うち numpy のボコーダ {vocoder * 1e3:.0f} ms）"
          f" = 実時間の {result['xrt']:.0f} 倍、読み {yomi * 1e3:.0f} ms 込みで {result['xrt_with_yomi']:.0f} 倍、読み込み {load:.2f} s、最大 RSS {result['peak_rss_mb']:.0f} MiB")


if __name__ == "__main__":
    main()
