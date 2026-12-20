"""docs/bench_chibi_memory_length.json から、1 文の長さと消費メモリのグラフ（1 ファイルの HTML）を作る。

  uv run --no-project --with numpy python plot_memory_length.py      → docs/memory_vs_length.html
  … python plot_memory_length.py --only onnx_no_arena                  → docs/memory_vs_length_onnx_no_arena.html（選んだものだけ。複数可）
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

DOCS = Path(__file__).resolve().parent / "docs"
ALL = {"onnx": "onnxruntime + numpy（分割前）", "onnx_no_arena": "onnxruntime + numpy（分割前、アリーナを切る）",
       "stream": "onnxruntime + numpy（分割処理）", "int8": "onnxruntime + numpy（分割処理・int8）", "ncnn": "ncnn（C++・int8）", "stream_low_memory": "同上、--low-memory", "torch": "PyTorch"}
SHORT = {"onnx": "ONNX 分割前", "onnx_no_arena": "ONNX 分割前、アリーナなし", "stream": "ONNX 分割処理 fp32",
         "int8": "ONNX 分割処理 int8", "ncnn": "ncnn int8（C++）", "stream_low_memory": "ONNX --low-memory", "torch": "PyTorch"}      # 線の右端のラベル
NAMES = {k: ALL[k] for k in ("onnx", "stream", "int8", "ncnn")}      # PyTorch も載せるなら --only onnx torch stream int8 ncnn
parser = argparse.ArgumentParser()
parser.add_argument("--only", choices=ALL, nargs="+")
ONLY = parser.parse_args().only
if ONLY:
    NAMES = {k: ALL[k] for k in ONLY}
ROWS = json.loads((DOCS / "bench_chibi_memory_length.json").read_text(encoding="utf-8"))["rows"]

series = []
for key, name in NAMES.items():
    r = [x for x in ROWS if x["backend"] == key]
    t, y = np.array([x["audio_s"] for x in r]), np.array([x["peak"] for x in r])
    c = np.polyfit(t, y, 2 if key.startswith("onnx") else 1)
    e = y - np.polyval(c, t)
    c = [0.0] * (3 - len(c)) + [float(v) for v in c]
    series.append({"key": key, "name": name, "short": SHORT[key], "t": t.tolist(), "y": y.tolist(), "fit": c, "r2": float(1 - (e @ e) / ((y - y.mean()) ** 2).sum()),
                   "err": float(abs(e).max())})
    print(f"{name}: {c[0]:.3f} t² + {c[1]:.2f} t + {c[2]:.0f} MiB  R² {series[-1]['r2']:.4f}  最大のずれ {series[-1]['err']:.0f} MiB")
if ONLY:
    title, note = (NAMES[ONLY[0]] + ": " if len(ONLY) == 1 else "") + "1 文の長さと消費メモリ", ""
else:
    title, note = "ncnn への移植で、長い文でも約 50 MiB に収まる", ""
top = math.ceil(max(max(s["y"]) for s in series) * 1.05 / 100) * 100
step = 100 if top <= 600 else 200
top = math.ceil(top / step) * step

formula = lambda s: (f"{s['fit'][0]:.2f} t² + " if s["fit"][0] else "") + f"{s['fit'][1]:.1f} t + {s['fit'][2]:.0f}"  # noqa: E731
fits = "".join(f"<tr><td><i class='k {s['key']}'></i>{s['name']}</td><td>{formula(s)}</td><td>{s['r2']:.3f}</td><td>{s['err']:.0f}</td></tr>" for s in series)
data = "".join(f"<tr><td>{t:.1f}</td>" + "".join(f"<td>{s['y'][i]:,.0f}</td>" for s in series) + "</tr>" for i, t in enumerate(series[0]["t"]))
HTML = """<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>1 文の長さと消費メモリ</title><style>
:root{color-scheme:light;--bg:#fff;--ink:#191919;--sub:#666;--grid:#e6e6e6;--onnx:#257de0;--onnx_no_arena:#f47230;--stream:#f47230;--int8:#6a4ce2;--ncnn:#d6337c;--stream_low_memory:#f47230;--torch:#00b894}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--ink:#efefef;--sub:#9c9c9c;--grid:#383838;--onnx:#338ced;--onnx_no_arena:#e76624;--stream:#e76624;--int8:#9887ef;--ncnn:#e0558f;--stream_low_memory:#e76624;--torch:#00a888}}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.6 system-ui,"Noto Sans CJK JP",sans-serif}main{max-width:920px;margin:auto;padding:24px}
h1{font-size:20px;margin:0 0 4px}p{margin:0 0 12px;color:var(--sub)}h2{font-size:15px;margin:24px 0 6px}
svg{display:block;width:100%;height:auto}svg text{fill:var(--sub);font-size:12px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:4px 14px 4px 0;text-align:right;border-bottom:1px solid var(--grid)}
th{font-weight:500;color:var(--sub)}#fits td:first-child,#fits th:first-child{text-align:left}
.k{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}.onnx{background:var(--onnx)}.onnx_no_arena{background:var(--onnx_no_arena)}.stream,.stream_low_memory{background:var(--stream)}.int8{background:var(--int8)}.ncnn{background:var(--ncnn)}.torch{background:var(--torch)}
.wrap{position:relative}#tip{position:absolute;display:none;pointer-events:none;background:var(--bg);border:1px solid var(--grid);border-radius:6px;padding:6px 10px;box-shadow:0 2px 8px #0003;white-space:nowrap}
</style></head><body><main><h1>__TITLE__</h1>
<p>合成中の最大 RSS（MiB）。点は実測（3 回の中央値）、線は当てはめ。1 スレッド、声 yamato。__NOTE__</p>
<div class="wrap"><svg id="c" viewBox="0 0 920 460" role="img" aria-label="1 文の長さと最大メモリの折れ線グラフ。値は下の表"></svg><div id="tip"></div></div>
<h2>当てはめた式（t = 1 文の長さ、秒）</h2><table id="fits"><tr><th>実行形態</th><th>最大メモリ（MiB）</th><th>R²</th><th>最大のずれ</th></tr>__FITS__</table>
<h2>実測値（MiB）</h2><table><tr><th>長さ（秒）</th>__HEAD__</tr>__DATA__</table></main><script>
const D=__JSON__,W=920,H=460,L=56,R=235,T=36,B=44,X=t=>L+t/32*(W-L-R),Y=v=>H-B-v/__TOP__*(H-T-B),c=document.getElementById("c"),tip=document.getElementById("tip");let h="";
for(let v=0;v<=__TOP__;v+=__STEP__)h+=`<line x1="${L}" x2="${X(29.6)}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)"/><text x="${L-8}" y="${Y(v)+4}" text-anchor="end">${v.toLocaleString()}</text>`;
for(let t=0;t<=30;t+=5)h+=`<text x="${X(t)}" y="${H-B+18}" text-anchor="middle">${t}</text>`;
h+=`<text x="${(L+W-R)/2}" y="${H-6}" text-anchor="middle">1 文の長さ（秒）</text><text x="4" y="14">最大メモリ（MiB）</text><line id="x" y1="${T}" y2="${H-B}" stroke="var(--sub)" visibility="hidden"/>`;
for(const s of D){const n=s.t.length-1,f=t=>(s.fit[0]*t+s.fit[1])*t+s.fit[2];let d="";for(let i=0;i<=60;i++){const t=s.t[0]+(s.t[n]-s.t[0])*i/60;d+=(i?"L":"M")+X(t).toFixed(1)+" "+Y(f(t)).toFixed(1)}
h+=`<path d="${d}" fill="none" stroke="var(--${s.key})" stroke-width="2" stroke-linecap="round"/>`+s.t.map((t,i)=>`<circle cx="${X(t)}" cy="${Y(s.y[i])}" r="4.5" fill="var(--${s.key})" stroke="var(--bg)" stroke-width="2"/>`).join("")}
// 右端のラベル。近い線どうしは 18px 以上あける
let low=-99;for(const s of [...D].sort((a,b)=>b.y.at(-1)-a.y.at(-1))){const v=s.y.at(-1);low=Math.max(Y(v)+4,low+18);
h+=`<text x="${X(s.t.at(-1))+12}" y="${low}"><tspan style="fill:var(--ink);font-weight:600">${Math.round(v).toLocaleString()} MiB</tspan>  ${s.short}</text>`}
c.innerHTML=h;const x=document.getElementById("x");
c.onpointermove=e=>{const b=c.getBoundingClientRect(),q=(e.clientX-b.left)*W/b.width;let i=0;D[0].t.forEach((t,j)=>{if(Math.abs(X(t)-q)<Math.abs(X(D[0].t[i])-q))i=j});const p=X(D[0].t[i]);
x.setAttribute("x1",p);x.setAttribute("x2",p);x.setAttribute("visibility","visible");tip.innerHTML=`<b>${D[0].t[i].toFixed(1)} 秒</b>`+D.map(s=>`<br><i class="k ${s.key}"></i>${s.name} <b>${Math.round(s.y[i]).toLocaleString()} MiB</b>`).join("");
tip.style.display="block";const l=p*b.width/W;tip.style.left=(l+tip.offsetWidth+12>b.width?l-tip.offsetWidth-12:l+12)+"px";tip.style.top="20px"};
c.onpointerleave=()=>{tip.style.display="none";x.setAttribute("visibility","hidden")};
</script></body></html>"""
for mark, value in {"__TITLE__": title, "__NOTE__": note, "__TOP__": str(top), "__STEP__": str(step),
                    "__HEAD__": "".join(f"<th>{s['name']}</th>" for s in series), "__FITS__": fits, "__DATA__": data, "__JSON__": json.dumps(series, ensure_ascii=False)}.items():
    HTML = HTML.replace(mark, value)
(DOCS / ("memory_vs_length" + ("_" + "_".join(ONLY) if ONLY else "") + ".html")).write_text(HTML, encoding="utf-8")
