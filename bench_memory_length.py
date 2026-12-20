"""1 文の長さと消費メモリ（最大 RSS, MiB）の関係を測る。Linux 専用。長さごとに新しいプロセスで 3 回、中央値。

  uv run --no-project --python 3.12 --with onnxruntime --with numpy python bench_memory_length.py --json docs/bench_chibi_memory_length.json
--repos と --weights（bench_memory.py と同じ）を付けると PyTorch 版も測る。段階ごとのピークは ONNX の 4 本とボコーダを呼ぶたびに測る。
"""
import bench_memory as bm  # noqa: I001  （スレッド数の環境変数を先に決める）

import argparse
import json
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PARTS = ["季節が変わるたびに、", "山の色も川の音も、", "少しずつ違って見えるので、"]
COUNTS = (0, 1, 2, 3, 4, 6, 8, 10, 12, 13, 14)      # 句の数（モデルの上限 3,000 フレーム = 32 s の手前まで）


def text(n):
    return "".join(PARTS[i % 3] for i in range(n)) + "毎年来ても飽きません。"


def child(backend, n, repos, weights):
    import numpy as np
    if backend == "torch":
        sys.path[:0] = [f"{repos}/chibi-tts/src", f"{repos}/chibi-yomi/src"]
        import torch
        from chibi_tts.infer import load, speak
        from chibi_tts.text import reader
        torch.set_num_threads(1)
        yomi, model = reader(f"{weights}/yomi", f"{weights}/yomi/words.tsv"), load(f"{weights}/tts")
        run = lambda: speak(model, yomi, text(n), "yamato")  # noqa: E731
        stages = {}
    else:
        import chibi_onnx
        tts = chibi_onnx.ChibiTTS(chibi_onnx.MODELS_INT8 if backend == "int8" else chibi_onnx.MODELS, threads=1, low_memory=backend == "stream_low_memory")
        stages, calls = {}, []

        def watch(name, fn):      # その段を実行している間の最大 RSS
            def f(*args):
                calls.append(name)
                bm.reset_peak()
                out = fn(*args)
                stages[name] = max(stages.get(name, 0), bm.rss()["peak"])
                return out
            return f

        class Session:
            def __init__(self, name):
                self.run = watch(name, getattr(tts, name).run)
        for name in ("yomi_reader", "yomi_accent", "tts_encoder", "tts_decoder"):
            setattr(tts, name, Session(name))
        inner = chibi_onnx.vocode

        def vocode(*args):
            calls.append("vocoder")
            bm.reset_peak()
            yield from inner(*args)
            stages["vocoder"] = max(stages.get("vocoder", 0), bm.rss()["peak"])
        chibi_onnx.vocode = vocode

        def run():
            calls.clear()
            return tts.speak(text(n), "yamato"), [c for c in calls if c == "vocoder"]
    loaded = bm.rss()["rss"]
    bm.reset_peak()
    peak = 0
    for _ in range(3):
        wave, said = run()
        peak = max(peak, bm.rss()["peak"], *stages.values())
    assert len(said) == 1, "長すぎて文が分かれた"
    print(json.dumps({"samples": int(np.asarray(wave).shape[0]), "loaded": loaded, "peak": peak, **stages}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repos")
    p.add_argument("--weights")
    p.add_argument("--json", type=Path)
    p.add_argument("--child", nargs=2)
    a = p.parse_args()
    if a.child:
        return child(a.child[0], int(a.child[1]), a.repos, a.weights)
    jobs = [(b, n) for b in (bm.BACKENDS if a.repos else bm.BACKENDS[:3]) for n in COUNTS]

    def measure(job):
        cmd = [sys.executable, "-W", "ignore", __file__, "--child", job[0], str(job[1])]
        if a.repos:
            cmd += ["--repos", a.repos, "--weights", a.weights]
        runs = [json.loads(subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True).stdout) for _ in range(3)]
        r = {k: round(statistics.median(x[k] for x in runs), 1) for k in runs[0] if k != "samples"}
        return {"backend": job[0], "chars": len(text(job[1])), "audio_s": round(runs[0]["samples"] / 24000, 3),
                "frames": runs[0]["samples"] // 256, **r, "spread": round(max(x["peak"] for x in runs) - min(x["peak"] for x in runs), 1)}
    with ThreadPoolExecutor(8) as pool:      # RSS はプロセスごとなので並べて測ってよい
        rows = list(pool.map(measure, jobs))
    for r in rows:
        print(r)
    if a.json:
        if a.json.exists():      # 測らなかった実行形態（以前の版の記録など）は残す
            rows = [r for r in json.loads(a.json.read_text(encoding="utf-8"))["rows"] if r["backend"] not in {x["backend"] for x in rows}] + rows
        a.json.write_text(json.dumps({"unit": "MiB", "threads": 1, "voice": "yamato", "repeat": 3, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
