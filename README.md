# Chibi-TTS for ONNX Runtime

日本語 TTS [chibi-tts](https://github.com/simulacra-inc/chibi-tts)（24 kHz、声 `yamato` / `mio`）と、読み・アクセント推定 [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) を **onnxruntime と numpy だけ** で動かす最小推論実装です。推論時に PyTorch・safetensors・`chibi_tts`・`chibi_yomi` は不要です。

- **fp32 / int8 (`MatMulNBits`) の両方に対応**: 公式の重みを 4 本の ONNX（fp32: 計 61 MB、int8: 計 19 MB）へ変換して実行。
- **PyTorch 版と高一致**: 12 文 × 2 声 × 3 設定で読みは全文一致、波形長も全件一致、SNR は最小 41 dB（int8 は公式 GGUF 基準で最小 45 dB）。`torch.randn` と同一の乱数列を numpy で再現しているため、同じ `seed` で同一の波形を生成。
- **省メモリ設計**: Attention の $T \times T$ 行列を ONNX の `Scan` で 64 行ずつ分割計算し、numpy の Source-Filter ボコーダも 64 フレーム（0.68 s）ずつストリーミング処理することで、長文でも $O(T^2)$ のメモリ増加を解消。
- **高速推論（CPU 1 スレッド）**: 音声 15.4 秒（6 文）を 238 ms（**実時間の 65×**、読み込みで **54×**）で合成（Intel Core i9-12900H、onnxruntime 1.32 + numpy 2.5）。

---

## クイックスタート

`models/`（または `models_int8/`）を準備したうえで実行します（作成手順は [モデルの生成](#モデルの生成) を参照）。

### CLI

```sh
# fp32 モデルで合成
uv run --no-project --with onnxruntime --with numpy \
  python chibi_onnx.py "今日はとてもいい天気ですね。" -o out.wav

# int8 モデルで合成
uv run --no-project --with onnxruntime --with numpy \
  python chibi_onnx.py "今日はとてもいい天気ですね。" --int8 -o out_int8.wav
```

主なオプション: `--voice yamato|mio`、`--speed`、`--pitch-shift`、`--pitch-range`、`--seed`、`--threads`、`--int8`、`--stream`、`--low-memory`。

### Python API

```python
from chibi_onnx import ChibiTTS, MODELS_INT8, write_wav

tts = ChibiTTS()                     # int8 版は ChibiTTS(MODELS_INT8)
wave = tts.speak("おはようございます。", voice="mio")
write_wav("out.wav", wave, tts.sample_rate)

# ストリーミング出力（float32、最大約 0.68 s ずつ）
for block in tts.speak_stream("おはようございます。", voice="yamato"):
    ...
```

---

## ディレクトリ構成

| ファイル | 内容 | 推論に必要 |
| --- | --- | :-: |
| `chibi_onnx.py` | 推論本体（ONNX 呼び出し、フレーム展開、numpy ボコーダ、CLI） | ○ |
| `chibi_text.py` | 文の分割、英単語置換、かな → 音素、無声化（標準ライブラリのみ） | ○ |
| `models/` | fp32 ONNX 4 本（計 61 MB、注意分割済み）+ `config.json` + `words.tsv`（git 管理外） | ○ |
| `models_int8/` | int8 ONNX 4 本（計 19 MB、`--int8` で使用。git 管理外） | △ |
| `export_onnx.py` | 公式重みから `models/` を生成（ここだけ PyTorch と元リポジトリを使用） | |
| `quantize_onnx.py` | `models/` と公式 int8 GGUF から `models_int8/` を生成（PyTorch 不要） | |
| `verify.py` | PyTorch 版との読み・波形一致検証 | |
| `bench.py` | 推論速度の測定 | |
| `bench_memory.py` / `bench_memory_length.py` | 消費メモリ（RSS）と文長依存性の測定（Linux 専用） | |
| `plot_memory_length.py` | `docs/bench_chibi_memory_length.json` からグラフ HTML を生成 | |
| `docs/chibi_tts_architecture.html` | モデル構成のインタラクティブ図解（ブラウザで開く） | |
| `docs/bench_chibi*.json` / `docs/memory_vs_length*` | 速度・メモリ測定データとグラフ | |

---

## モデルの生成

### 1. fp32 モデル（`models/`）の生成

公式リポジトリ（[chibi-tts](https://github.com/simulacra-inc/chibi-tts), [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi)）を `/path/to/repos/{chibi-tts,chibi-yomi}` に clone し、Hugging Face の公式重みを `/path/to/chibi-weights/{tts,yomi}` に配置してから実行します。

```sh
uv run --no-project --python 3.12 \
  --with torch==2.12.0 --with numpy --with safetensors --with onnx --with onnxscript \
  python export_onnx.py --repos /path/to/repos --weights /path/to/chibi-weights
```

Attention はデフォルトで 64 行ずつの `Scan` に書き換えられます（`--attention-rows` で変更可能）。

### 2. int8 モデル（`models_int8/`）の生成

Hugging Face で配布されている公式 GGUF ファイルを以下に配置します。

- `simulacra-inc/chibi-tts`: `chibi-runtime/chibi-tts-int8.gguf` → `<weights>/tts/chibi-runtime/`
- `simulacra-inc/chibi-yomi`: `chibi-runtime/chibi-yomi-int8.gguf` → `<weights>/yomi/chibi-runtime/`

その後、PyTorch を使わずに `models/` から `models_int8/` を生成できます。

```sh
uv run --no-project --with onnx --with numpy \
  python quantize_onnx.py --weights /path/to/chibi-weights
```

---

## 処理フロー

| 段 | 実行 | 入力 → 出力 |
| --- | --- | --- |
| 読み | `yomi_reader.onnx`（fp32: 32.1 MB / int8: 9.6 MB） | 文字 → かな（CTC）と文字特徴 |
| アクセント | `yomi_accent.onnx`（fp32: 10.0 MB / int8: 3.0 MB） | モーラ → 下がり目・句の境界・長音 |
| 音素化・無声化 | Python (`chibi_text.py`) | かな → 音素とピッチ |
| エンコーダ・継続長 | `tts_encoder.onnx`（fp32: 7.2 MB / int8: 2.6 MB） | 音素 → 隠れ状態・フレーム数 |
| フレーム展開 | numpy | 音素列 → フレーム列（93.75 fps） |
| 韻律・音響 | `tts_decoder.onnx`（fp32: 11.7 MB / int8: 3.7 MB） | フレーム → F0・フィルタ係数（ケプストラム） |
| ボコーダ | numpy (`chibi_onnx.py`) | パルス列 + 雑音に STFT フィルタを掛けて 24 kHz 波形生成 |

---

## PyTorch 版との一致検証

`verify.py` で 12 文 × 2 声 × 3 設定を比較しました。読みは全文一致、波形長も全件一致、SNR は最小 41 dB です。`torch.randn` と同じ乱数列を numpy で再現しているため、同じ `seed` であれば float32 の丸め誤差を除いて同一の音になります。

```sh
# fp32 検証
uv run --no-project --python 3.12 \
  --with torch==2.12.0 --with numpy --with safetensors --with onnxruntime \
  python verify.py --repos /path/to/repos --weights /path/to/chibi-weights

# int8 検証（公式 GGUF の値を読ませた PyTorch と比較: 最小 SNR 45 dB）
uv run --no-project --python 3.12 \
  --with torch==2.12.0 --with numpy --with safetensors --with onnxruntime --with onnx \
  python verify.py --repos /path/to/repos --weights /path/to/chibi-weights --models models_int8 --int8
```

---

## 速度と int8 比較

Intel Core i9-12900H、1 スレッド、6 文（音声 15.4 s）、声 `yamato`。

| 実行形態 | 声のモデル | 実時間の何倍 | 読みを含めて |
| --- | ---: | ---: | ---: |
| PyTorch 2.12 fp32 | 184 ms | 83× | 64× |
| **onnxruntime 1.32 + numpy 2.5 fp32（本実装）** | **238 ms** | **65×** | **54×** |
| **onnxruntime 1.32 + numpy 2.5 int8（本実装）** | **261 ms** | **59×** | **51×** |
| chibi-runtime wasm（relaxed SIMD, int4） | 470 ms | 33× | 25× |

fp32 の 238 ms のうち 107 ms は numpy のボコーダです。読みは 6 文で 46 ms、モデル読み込みは 0.12 s。

### fp32 vs int8 (`MatMulNBits`)

int8 版は公式 GGUF（Q8_0、32 要素ごとスケール）の値を再量子化せずにそのまま `MatMulNBits`（8 bit, `block_size=32`）へ移しています（onnxruntime 1.32.0 で確認）。

| 項目 | fp32 | int8 |
| --- | ---: | ---: |
| モデルファイル合計 | 61 MB | 19 MB |
| 読み込み後の RSS | 137 MiB | 93 MiB |
| 合成中の最大 RSS（1.7 s / 29.3 s の文） | 146 / 212 MiB | 103 / 160 MiB |
| 声のモデル（6 文, 15.4 s, 1 スレッド） | 243 ms | 261 ms |
| 読み（6 文） | 47 ms | 39 ms |

- **fp32 との違い**: コーパス 1,500 文で読み・アクセントが異なったのは 5 文（うちかな違いは 2 文）。400 文 × 2 声で F0 差は中央値 1.2 セント、調波包絡差は中央値 0.04 dB。約 3 割の発話で長さが 1〜3 フレーム（1 フレーム = 10.7 ms）変化します。
- 声は重みだけ int8 にして fp32 で計算（`accuracy_level=1`）、読みは入力も int8 にして整数計算（`accuracy_level=4`）しています。声も整数計算にすると約 1 割速くなりますが、公式 int8 の波形とは一致しなくなります（`quantize_onnx.py --tts-level 4`）。

---

## 消費メモリと省メモリのしくみ

読み（chibi-yomi）と声のモデルを両方読み込んだプロセスの最大 RSS（MiB）。1 スレッド、声 `yamato`、途中に句点のない 1 文。

| 実行形態 | 1.9 s の文 | 12.1 s の文 | 28.2 s の文 |
| --- | ---: | ---: | ---: |
| **onnxruntime + numpy int8** | **103** | **123** | **152** |
| **onnxruntime + numpy fp32** | **145** | **163** | **196** |
| 〃 `--low-memory` | 144 | 159 | 181 |
| 分割処理を入れる前（ONNX fp32） | 165 | 351 | 991 |
| PyTorch fp32 | 608 | 652 | 720 |
| chibi-runtime ネイティブ int4 | 18 | 31 | 68 |
| chibi-runtime wasm int4（Node 込み） | 110 | 109 | 125 |

- モデル読み込み時点の RSS は fp32 で 137 MiB（Python 16 + ライブラリ 34 + モデル 87）、int8 で 93 MiB。合成時の作業領域は 28.2 s の文で約 65 MiB（分割前は 約 850 MiB）。
- 短い文のあとに長い文を合成するとアロケータの断片化で RSS が増えることがあり（29.3 s の文で 245 MiB）、`--low-memory`（Linux glibc の `M_MMAP_THRESHOLD` 設定）で 178 MiB に抑えられます（29.3 s の文で約 4 割低速化）。

### メモリを抑えるしくみ

| 部分 | 分割前 | 本実装 |
| --- | --- | --- |
| Attention（ONNX グラフ内） | $T \times T$ のスコア表を丸ごと確保 | 64 行ずつ `Scan` で計算して破棄（`export_onnx.py` の `chunk_attention`） |
| 波形生成（numpy ボコーダ） | 文全体のスペクトルを保持 | 64 フレーム（0.68 s）ずつ処理し、パルス位相・乱数・窓の重なりのみ持ち越し |
| onnxruntime セッション | CPU メモリアリーナが作業領域を保持 | `enable_cpu_mem_arena = False`, `enable_mem_reuse = False` で都度返却 |

`speak_stream()` / `--stream` はボコーダ出力をブロック単位で返しますが、Transformer は文全体を参照するため最初のブロックはニューラルネット処理の完了後に出ます（6.7 s の文で 91 ms、全体 133 ms）。

### 1 文の長さとの関係

![1 文の長さと消費メモリ](docs/memory_vs_length.png)

![fp32 と int8 の比較](docs/memory_vs_length_stream_int8.png)

最大 RSS（MiB）は 1 文の長さ $t$（秒、1.7〜29.3 s の 11 点）に対して以下で近似できます。

| 実行形態 | 近似式 | $R^2$ |
| --- | --- | ---: |
| **onnxruntime + numpy（分割処理・fp32）** | $2.1 t + 140$ | 0.966 |
| **onnxruntime + numpy（分割処理・int8）** | $2.0 t + 100$ | 0.991 |
| 分割処理を入れる前 | $0.63 t^2 + 12.1 t + 134$ | 0.999 |
| PyTorch fp32 | $4.4 t + 600$ | 1.000 |

測定は `bench_memory_length.py`、作図は `plot_memory_length.py`（インタラクティブなグラフは `docs/memory_vs_length.html`）。

---

## 関連リポジトリ

- [Chibi-TTS_for_M5CoreP4X](https://github.com/nnn112358/Chibi-TTS_for_M5CoreP4X): M5Stack CoreP4X（ESP32-P4 PIE SIMD + M5Unified）向けスタンドアロン C++17 実装

---

## ライセンス・謝辞

- 本リポジトリのコードは Apache License 2.0（[LICENSE](LICENSE)）の下で公開しています。
- 元のモデル・ソースコード・重みは [simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts) および [simulacra-inc/chibi-yomi](https://github.com/simulacra-inc/chibi-yomi)（Apache License 2.0）に基づいています。`chibi_text.py` は元実装からの抜粋、`chibi_onnx.py` は移植です。
