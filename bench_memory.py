"""消費メモリ（RSS）を段階ごとに測る。Linux 専用（/proc を読む）。1 スレッド、文の長さごとに新しいプロセスで 3 回ずつ。

  uv run --no-project --python 3.12 --with onnxruntime --with numpy python bench_memory.py --json docs/bench_chibi_memory.json
PyTorch 版も比べるとき（元のリポジトリと重みが要る）:
  uv run --no-project --python 3.12 --with torch==2.12.0 --with numpy --with safetensors --with onnxruntime \
    python bench_memory.py --repos /path/to/repos --weights /path/to/chibi-weights --json docs/bench_chibi_memory.json

anon はプロセスが確保した分、file はライブラリなどファイルの写像（他のプロセスと共有できる）。peak は合成中の RSS の最大。
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

CLAUSE = "季節が変わるたびに、山の色も川の音も少しずつ違って見えるので、"
TEXTS = {"short": "今日はとてもいい天気ですね。", "medium": CLAUSE * 2 + "毎年来ても飽きません。", "long": CLAUSE * 5 + "毎年来ても飽きません。"}
BACKENDS = ("stream", "int8", "stream_low_memory", "torch")      # JSON の onnx / onnx_no_arena は、分割処理を入れる前の版の記録


def rss():
    s = dict(l.split(":", 1) for l in open("/proc/self/status"))
    mb = lambda k: int(s[k].split()[0]) / 1024  # noqa: E731
    return {"rss": mb("VmRSS"), "anon": mb("RssAnon"), "file": mb("RssFile"), "peak": mb("VmHWM")}


def reset_peak():
    Path("/proc/self/clear_refs").write_text("5")


def child(backend, text, repos, weights):
    out = {"python": rss()}
    if backend == "torch":
        sys.path[:0] = [f"{repos}/chibi-tts/src", f"{repos}/chibi-yomi/src"]
        import torch
        from chibi_tts.infer import load, speak
        from chibi_tts.text import reader
        torch.set_num_threads(1)
        out["import"] = rss()
        yomi = reader(f"{weights}/yomi", f"{weights}/yomi/words.tsv")
        model = load(f"{weights}/tts")
        run = lambda: speak(model, yomi, text, "yamato")  # noqa: E731
        size = lambda r: (len(r[0]), len(r[1]))  # noqa: E731
    else:
        import chibi_onnx
        out["import"] = rss()
        tts = chibi_onnx.ChibiTTS(chibi_onnx.MODELS_INT8 if backend == "int8" else chibi_onnx.MODELS, threads=1, low_memory=backend == "stream_low_memory")
        run = lambda: tts.speak(text, "yamato")  # noqa: E731
        size = lambda r: (len(r), 1)  # noqa: E731
    out["load"] = rss()
    reset_peak()
    samples, utterances = size(run())
    for _ in range(2):
        run()
    out["speak"] = rss()
    out["audio_s"], out["utterances"] = samples / 24000, utterances
    print(json.dumps(out))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repos")
    p.add_argument("--weights")
    p.add_argument("--json", type=Path)
    p.add_argument("--child", nargs=2)
    a = p.parse_args()
    if a.child:
        return child(a.child[0], TEXTS[a.child[1]], a.repos, a.weights)
    results = {}
    for backend in BACKENDS if a.repos else BACKENDS[:3]:
        results[backend] = {}
        for name in TEXTS:
            cmd = [sys.executable, "-W", "ignore", __file__, "--child", backend, name]
            if a.repos:
                cmd += ["--repos", a.repos, "--weights", a.weights]
            runs = [json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout) for _ in range(3)]
            r = {s: {k: round(statistics.median(x[s][k] for x in runs), 1) for k in runs[0][s]} for s in ("python", "import", "load", "speak")}
            r["peak_spread"] = round(max(x["speak"]["peak"] for x in runs) - min(x["speak"]["peak"] for x in runs), 1)
            r["audio_s"], r["utterances"] = round(runs[0]["audio_s"], 2), runs[0]["utterances"]
            results[backend][name] = r
            print(f"{backend:14s} {name:6s} {r['audio_s']:5.1f} s ({r['utterances']} 文)  Python {r['python']['rss']:.0f} → import {r['import']['rss']:.0f} → "
                  f"読み込み {r['load']['rss']:.0f} → 合成中の最大 {r['speak']['peak']:.0f} MB  合成後 {r['speak']['rss']:.0f}"
                  f" (anon {r['speak']['anon']:.0f} + file {r['speak']['file']:.0f})  ばらつき {r['peak_spread']}")
    if a.json:
        old = json.loads(a.json.read_text(encoding="utf-8")) if a.json.exists() else {}
        results = old.get("results", {}) | results
        a.json.write_text(json.dumps(old | {"unit": "MiB (RSS)", "threads": 1, "voice": "yamato", "repeat": 3, "texts": TEXTS, "results": results},
                                     ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
