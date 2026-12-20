# Chibi-TTS for ONNX Runtime

日本語 TTS [chibi-tts](https://github.com/simulacra-inc/chibi-tts) と、読み・アクセント推定 [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) を、**`onnxruntime` と `numpy` だけ**で動かす推論実装です。推論時に PyTorch や公式パッケージは要りません。

- **出力**: 24 kHz、声は `yamato` と `mio` の 2 種類
- **モデル**: fp32（61 MB）と int8（19 MB）
- **速度**: CPU 1 スレッドで実時間の約 54 倍（fp32、読み推定込み）
- **メモリ**: 約 29 秒の 1 文でも最大 209 MiB（fp32）/ 160 MiB（int8）
- **精度**: PyTorch 版と読みが一致し、波形の SNR は 41 dB 以上（[検証](#検証)）
- **C++ 版**: Python を使わない onnxruntime C++ API 版もあります（[`cpp/`](#c-版cpp)）。メモリは Python 版より約 34 MiB 少なくなります

## セットアップ

[uv](https://docs.astral.sh/uv/) と Python 3.10 以上が必要です。ONNX モデルはリポジトリに含まれないため、初回だけ公式の重みから変換します。PyTorch を使うのは、この変換と検証のときだけです。

### 1. ソースと重みを取得

```sh
git clone https://github.com/nnn112358/Chibi-TTS_onnx
cd Chibi-TTS_onnx

# 変換に使う公式ソース
git clone https://github.com/simulacra-inc/chibi-tts ../chibi-src/chibi-tts
git clone https://github.com/simulacra-inc/chibi-yomi ../chibi-src/chibi-yomi

# 公式の重み（*.gguf は int8 版を作る場合のみ必要）
uvx --from huggingface_hub hf download simulacra-inc/chibi-tts \
  config.json model.safetensors chibi-runtime/chibi-tts-int8.gguf \
  --local-dir ../chibi-weights/tts
uvx --from huggingface_hub hf download simulacra-inc/chibi-yomi \
  config.json model.safetensors words.tsv chibi-runtime/chibi-yomi-int8.gguf \
  --local-dir ../chibi-weights/yomi
```

### 2. fp32 モデルを作る（`models/`）

```sh
uv run --no-project --python 3.12 \
  --with torch==2.12.0 --with numpy --with safetensors --with onnx --with onnxscript \
  python tools/export_onnx.py --repos ../chibi-src --weights ../chibi-weights
```

### 3. int8 モデルを作る（`models_int8/`、任意）

手順 2 の `models/` を元に、公式 int8 GGUF の値を再量子化せずに移します。

```sh
uv run --no-project --with onnx --with numpy \
  python tools/quantize_onnx.py --weights ../chibi-weights
```

int8 版は 8 bit の `MatMulNBits` を使うため、新しめの onnxruntime が必要です（1.32.0 で確認）。

## 使い方

### CLI

```sh
uv run chibi-tts "今日はとてもいい天気ですね。" -o out.wav
uv run chibi-tts "今日はとてもいい天気ですね。" --int8 --voice mio -o out_int8.wav
```

| オプション | 既定値 | 内容 |
| --- | --- | --- |
| `-o`, `--output` | `out.wav` | 出力 WAV のパス |
| `--voice` | `yamato` | 声（`yamato` / `mio`） |
| `--speed` | `1.0` | 話速（0.25〜4.0） |
| `--pitch-shift` | `0.0` | 声の高さ（log F0 に加算。0.058 で約半音） |
| `--pitch-range` | `1.0` | 抑揚の倍率（0.0〜3.0） |
| `--seed` | `0` | 乱数シード |
| `--int8` | – | `models_int8/` を使う |
| `--models` | `models/` | モデルのディレクトリを指定する |
| `--threads` | `0` | スレッド数（0 は自動） |
| `--stream` | – | 波形を逐次書き出す（ピーク正規化なし） |
| `--low-memory` | – | 空きメモリをすぐ OS に返す（Linux glibc 専用。長文では遅くなる） |

### Python API

```python
from chibi_onnx import ChibiTTS, write_wav

tts = ChibiTTS()  # int8 版は ChibiTTS(MODELS_INT8)。MODELS_INT8 も chibi_onnx から import できる
wave = tts.speak("おはようございます。", voice="mio")  # float32 の numpy 配列
write_wav("out.wav", wave, tts.sample_rate)

# ストリーミング: 波形ブロック（最大約 0.7 秒）を順に受け取る
for chunk in tts.speak_stream("おはようございます。", voice="yamato"):
    ...
```

`speak` と `speak_stream` は、`speed`、`pitch_shift`、`pitch_range`、`seed` も受け取ります。長いテキストは自動で分割して合成します。

既定のモデルの場所は、このリポジトリ直下の `models/` と `models_int8/` です。別の場所に置く場合は `ChibiTTS("/path/to/models")` のように指定してください。

### C++ 版（`cpp/`）

onnxruntime の C++ API で同じモデルを動かす版です。実行時に Python は要りません。文字処理・ボコーダ・コマンドの C++ ソースは [Chibi-TTS_ncnn](https://github.com/nnn112358/Chibi-TTS_ncnn) のものをコピーし、`include/net.h` を ncnn の代わりに置いています。ビルドには CMake 3.18 以上、C++17 コンパイラ、OpenMP が必要です。

```sh
# onnxruntime 1.32.0 の公式配布物（Linux x64 / aarch64）を自動で取得してビルド
cmake -S cpp -B cpp/build && cmake --build cpp/build -j
# 手元の onnxruntime を使う場合: cmake -S cpp -B cpp/build -DORT_ROOT=/path/to/onnxruntime-linux-x64-1.32.0

# C++ 版が読む config.tsv を、モデルフォルダの config.json から作る（初回だけ）
uv run --no-project python tools/make_config_tsv.py models
uv run --no-project python tools/make_config_tsv.py models_int8

cpp/build/chibi "今日はとてもいい天気ですね。" -o out.wav --models models_int8 --threads 4
```

オプションは `--voice`、`--speed`、`--pitch-shift`、`--pitch-range`、`--seed`、`--threads`、`--stream` です（`chibi` だけで一覧を表示）。`--integer` は ncnn 版の名残で、この版では効きません。C++ 版と Python 版の出力は、読みが一致し、波形もほぼ同じです（onnxruntime の計算順の違いで、実行ごとに最下位 1 ビットが変わることがあります）。

## 性能（ncnn との同一条件比較）

Intel Core i9-12900H、1 スレッド、onnxruntime 1.32、numpy 2.5、声 `yamato` での同一条件比較です（生データ: [docs/bench_onnx_vs_ncnn.json](docs/bench_onnx_vs_ncnn.json)）。

| 項目 | ONNX fp32 | ONNX int8 | *(比較)* ncnn int8 (`int=1`) | *(比較)* ncnn int8 (`int=2`) |
| --- | ---: | ---: | ---: | ---: |
| モデルサイズ | 61 MB | 19 MB | 17 MB | 17 MB |
| 6 文 15.4 秒（声合成 RTF / 時間） | 0.0155 / 238 ms (65×) | 0.0169 / 261 ms (59×) | 0.0109 / 167 ms (92×) | **0.0090 / 139 ms (111×)** |
| 6 文 15.4 秒（全体 RTF / 時間） | 0.0185 / 284 ms (54×) | 0.0194 / 300 ms (51×) | 0.0129 / 199 ms (77×) | **0.0111 / 171 ms (90×)** |
| 短文 1.7 秒（声 RTF / 最大 RSS） | 0.0160 (62×) / 145 MiB | 0.0170 (59×) / 103 MiB | 0.0109 (92×) / **30 MiB** | **0.0082 (122×)** / 31 MiB |
| 中文 13.2 秒（声 RTF / 最大 RSS） | 0.0197 (51×) / 168 MiB | 0.0196 (51×) / 125 MiB | 0.0171 (59×) / **44 MiB** | **0.0157 (64×)** / 50 MiB |
| 長文 29.3 秒（声 RTF / 最大 RSS） | 0.0272 (37×) / 209 MiB | 0.0271 (37×) / 160 MiB | 0.0261 (38×) / **69 MiB** | **0.0249 (40×)** / 79 MiB |

![ONNX Runtime vs ncnn 同一条件比較（消費メモリ・RTF）](docs/memory_vs_length.png)

速度・省メモリ重視なら C++17 版の [Chibi-TTS_ncnn](https://github.com/nnn112358/Chibi-TTS_ncnn)、Python 環境での手軽な組み込みや fp32 基準推論には本リポジトリ（ONNX Runtime）が適しています。

Python 版と C++ 版を、別の日に同じ条件（Intel Core i9-12900H、6 文 15.4 秒、読み＋声合成の合計、1 回の慣らし＋5 回の中央値 × 3 プロセスの中央値）で比べた結果です。上の表とは測定日が違うため、値は少しずれます。

| 実装 | 1 スレッド（時間 / RTF） | 4 スレッド（時間 / RTF） | 最大 RSS（6 文 / 28.2 秒の 1 文、1 スレッド） |
| --- | ---: | ---: | ---: |
| Python fp32 | 289 ms / 0.0188 | 402 ms / 0.0261 | 147 / 195 MiB |
| Python int8 | 295 ms / 0.0192 | 380 ms / 0.0247 | 107 / 154 MiB |
| C++ fp32 | 218 ms / 0.0142 | **200 ms / 0.0130** | 113 / 178 MiB |
| C++ int8 | 250 ms / 0.0162 | 206 ms / 0.0134 | **73 / 98 MiB** |

C++ 版は、メモリが Python 版より約 34 MiB（長文では 17〜56 MiB）少なく、4 スレッドでは時間が約半分です。Python 版の 4 スレッドは、プロセスごとのばらつきが大きく出ました（252〜399 ms）。

手元の環境では次のコマンドで測定できます。`--int8` を付けると int8 版を測ります。

```sh
uv run python tools/bench.py
```

## しくみ

| 段階 | 実行 | 入力 → 出力 |
| --- | --- | --- |
| 読み | `yomi_reader.onnx` | 文字 → かな |
| アクセント | `yomi_accent.onnx` | モーラ → アクセントの下がり目・句の境界・長音 |
| 音素化 | `text.py` | かな → 音素とピッチ（無声化を含む） |
| 継続長 | `tts_encoder.onnx` | 音素 → 隠れ状態とフレーム数 |
| 展開 | `engine.py` | 音素単位 → フレーム単位 |
| 韻律・音響 | `tts_decoder.onnx` | フレーム → F0 とケプストラム |
| ボコーダ | `vocoder.py` | F0 とケプストラム → 24 kHz 波形 |

長い文でもメモリを抑えるため、次の 3 点を変えています。

- **Attention**: 64 行ずつ ONNX の `Scan` で計算し、T×T の中間データを一度に持たない
- **ボコーダ**: 64 フレーム（約 0.7 秒）ずつ波形を生成する
- **onnxruntime**: CPU メモリアリーナを無効にし、作業領域を抱え込まない

## 検証

`tools/verify.py` は、12 の文章 × 2 つの声 × 3 つの設定で、公式 PyTorch 実装と出力を比べます。

| 対象 | 比較相手 | 読み・波形の長さ | 波形の SNR（最小） |
| --- | --- | --- | ---: |
| fp32 | PyTorch + 公式の重み | すべて一致 | 41 dB |
| int8 | PyTorch + 公式 int8 GGUF | すべて一致 | 45 dB |

```sh
uv run --no-project --python 3.12 \
  --with torch==2.12.0 --with numpy --with safetensors --with onnxruntime --with onnx \
  python tools/verify.py --repos ../chibi-src --weights ../chibi-weights
```

int8 版を検証するときは、末尾に `--models models_int8 --int8` を付けます。

## ファイル構成

```text
src/chibi_onnx/
├── cli.py              CLI（chibi-tts コマンド）
├── engine.py           推論本体（ChibiTTS）
├── text.py             正規化・文分割・音素化・無声化
└── vocoder.py          ボコーダ・乱数（torch.randn 互換）・WAV 書き出し
tools/
├── export_onnx.py      公式の重み → models/
├── quantize_onnx.py    models/ + 公式 int8 GGUF → models_int8/
├── verify.py           PyTorch 版との一致検証
├── bench.py            速度と最大 RSS の測定
└── make_config_tsv.py  models/config.json → models/config.tsv（C++ 版用）
cpp/
├── CMakeLists.txt      ビルド設定（onnxruntime を自動で取得）
├── include/net.h       ncnn の <net.h> の代わり（Net = onnxruntime のセッション）
├── include/chibi/      chibi.h（Chibi-TTS_ncnn からのコピー）
└── src/
    ├── chibi.cpp       推論本体（onnxruntime C++ API）
    └── text.cpp・vocoder.cpp・main.cpp・tables.h  Chibi-TTS_ncnn からのコピー
```

## 関連リポジトリ

- [simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts)、[simulacra-inc/chibi-yomi](https://github.com/simulacra-inc/chibi-yomi): 元のモデルとコード（Apache License 2.0）
- [Chibi-TTS_ncnn](https://github.com/nnn112358/Chibi-TTS_ncnn): C++17 + ncnn による超軽量・高速実装（6 文 32 MiB、最小 RTF 0.0059）
- [Chibi-TTS_for_M5CoreP4X](https://github.com/nnn112358/Chibi-TTS_for_M5CoreP4X): M5Stack CoreP4X（ESP32-P4）向けの C++17 実装

## ライセンス・作者

- Author: [@nnn112358](https://github.com/nnn112358)
- License: [Apache License 2.0](LICENSE)
