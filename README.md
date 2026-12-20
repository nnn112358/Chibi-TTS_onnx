# Chibi-TTS for ONNX Runtime

日本語 TTS [chibi-tts](https://github.com/simulacra-inc/chibi-tts)（24 kHz、`yamato` / `mio`）と読み・アクセント推定 [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) を **onnxruntime と numpy だけ** で動かす最小推論実装です。推論時に PyTorch や公式パッケージは不要です。

- **最小依存**: 推論時の依存は `onnxruntime` と `numpy` のみ。
- **fp32 / int8 (`MatMulNBits`) 対応**: 4 本の ONNX（fp32: 61 MB / int8: 19 MB）で動作。
- **省メモリ設計**: Attention の 64 行分割（ONNX `Scan`）＋ 64 フレーム単位のストリーミングボコーダにより、長文でも $O(T^2)$ のメモリ増加を回避。
- **高速・高精度**: CPU 1 スレッドで実時間の **65×**（読み含め **54×**）、PyTorch 版と読み全件一致・波形 SNR 最小 41 dB（int8 は公式 GGUF 基準で最小 45 dB）。

---

## 使い方

事前に [モデルの準備](#モデルの準備) で `models/`（または `models_int8/`）を生成してください。

### CLI

```sh
# fp32
uv run chibi-tts "今日はとてもいい天気ですね。" -o out.wav

# int8
uv run chibi-tts "今日はとてもいい天気ですね。" --int8 -o out_int8.wav
```

`PYTHONPATH=src python -m chibi_onnx ...` でも実行できます。  
オプション: `--voice yamato|mio`, `--speed`, `--pitch-shift`, `--pitch-range`, `--seed`, `--threads`, `--int8`, `--stream`, `--low-memory`

### Python API

```python
from chibi_onnx import ChibiTTS, MODELS_INT8, write_wav

tts = ChibiTTS()                     # int8 版は ChibiTTS(MODELS_INT8)
wave = tts.speak("おはようございます。", voice="mio")
write_wav("out.wav", wave, tts.sample_rate)

# ストリーミング出力（float32、最大約 0.68 s ずつ）
for chunk in tts.speak_stream("おはようございます。", voice="yamato"):
    ...
```

---

## 構成

```text
Chibi-TTS_onnx/
├── pyproject.toml              # パッケージ・CLI 定義 (chibi-tts)
├── src/
│   └── chibi_onnx/
│       ├── __init__.py         # 公開 API
│       ├── __main__.py         # python -m chibi_onnx
│       ├── cli.py              # CLI エントリポイント
│       ├── engine.py           # ONNX 推論エンジン本体 (ChibiTTS)
│       ├── vocoder.py          # 乱数 (torch.randn 互換) + STFT ボコーダ + WAV 保存
│       └── text.py             # テキスト正規化・文分割・音素化・無声化
├── tools/
│   ├── export_onnx.py          # 公式 PyTorch 重み → models/ (fp32 ONNX 4 本)
│   ├── quantize_onnx.py        # models/ + 公式 int8 GGUF → models_int8/ (MatMulNBits)
│   ├── verify.py               # PyTorch 実装との読み・波形一致検証
│   └── bench.py                # 推論速度・最大 RSS ベンチマーク
└── docs/
    └── memory_vs_length.png
```

処理パイプライン:
`テキスト` → `yomi_reader.onnx`（かな） → `yomi_accent.onnx`（アクセント） → `text.py`（音素・無声化） → `tts_encoder.onnx`（継続長） → `numpy`（フレーム展開） → `tts_decoder.onnx`（F0・ケプストラム） → `vocoder.py`（STFT Source-Filter ボコーダ） → `24 kHz 波形`

---

## モデルの準備

### 1. fp32 モデル（`models/`）

[chibi-tts](https://github.com/simulacra-inc/chibi-tts) / [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) を `/path/to/repos/` に clone し、Hugging Face の公式重みを `/path/to/chibi-weights/{tts,yomi}` に配置して実行します。

```sh
uv run --no-project --python 3.12 \
  --with torch==2.12.0 --with numpy --with safetensors --with onnx --with onnxscript \
  python tools/export_onnx.py --repos /path/to/repos --weights /path/to/chibi-weights
```

### 2. int8 モデル（`models_int8/`、任意）

公式 GGUF（`chibi-tts-int8.gguf`, `chibi-yomi-int8.gguf`）を `<weights>/{tts,yomi}/chibi-runtime/` に配置し、PyTorch なしで変換できます（onnxruntime 1.32.0 で確認）。

```sh
uv run --no-project --with onnx --with numpy \
  python tools/quantize_onnx.py --weights /path/to/chibi-weights
```

---

## 性能とメモリ

Intel Core i9-12900H、CPU 1 スレッド、onnxruntime 1.32 + numpy 2.5、声 `yamato`。

| 項目 | fp32 | int8 (`MatMulNBits`) |
| --- | ---: | ---: |
| モデル合計サイズ（4 本） | 61 MB | 19 MB |
| 6 文（音声 15.4 s）合成時間 | 238 ms（**65×**） | 261 ms（**59×**） |
| 読み（chibi-yomi）込み | 284 ms（**54×**） | 300 ms（**51×**） |
| モデル読み込み後 RSS | 137 MiB | 93 MiB |
| 合成時最大 RSS（1.7 s / 29.3 s） | 146 / 212 MiB | 103 / 160 MiB |

![1 文の長さと消費メモリ](docs/memory_vs_length.png)

- **省メモリの仕組み**: Attention は `tools/export_onnx.py` で 64 行ずつの `Scan` に分割して $T \times T$ の中間領域を削減し、ボコーダも 64 フレーム単位で処理。さらに onnxruntime の CPU メモリアリーナを無効化して作業領域を都度返却します。
- **検証・計測**: `tools/verify.py`（PyTorch 版との一致確認）、`tools/bench.py`（速度・RSS 計測）。

---

## 関連リポジトリ・ライセンス

- 関連: [Chibi-TTS_for_M5CoreP4X](https://github.com/nnn112358/Chibi-TTS_for_M5CoreP4X)（M5Stack CoreP4X / ESP32-P4 向け C++17 スタンドアロン実装）
- 本リポジトリは Apache License 2.0（[LICENSE](LICENSE)）の下で公開しています。元のモデル・コードは [simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts)・[simulacra-inc/chibi-yomi](https://github.com/simulacra-inc/chibi-yomi)（Apache License 2.0）に基づきます。
