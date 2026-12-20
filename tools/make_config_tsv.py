# Author: @nnn112358
"""C++ 版が読む config.tsv を、モデルフォルダの config.json から作る（標準ライブラリのみ）。

  python tools/make_config_tsv.py models        # models/config.tsv
  python tools/make_config_tsv.py models_int8

中身と並びは Chibi-TTS_ncnn の tools/convert.py が作る config.tsv と同じ。
"""
import json
import sys
from pathlib import Path

TTS_KEYS = (
    "sample_rate", "hop", "f0_min", "f0_max", "synth_fft", "synth_hop", "noise_fft", "noise_hop",
    "cep_causal", "cep_anti", "noise_cep", "harmonic_limit", "phase_noise", "phase_noise_start",
    "phase_noise_full", "phase_noise_smooth", "max_tokens", "max_frames", "pitch_reference_hz", "voices", "symbols",
)
YOMI_KEYS = ("chars", "tokens", "moras", "boundaries", "max_chars", "accent_max_moras")


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = Path(sys.argv[1])
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    lines = []
    for key, value in [(k, config["tts"][k]) for k in TTS_KEYS] + [(k, config["yomi"][k]) for k in YOMI_KEYS]:
        values = [str(v) for v in (value if isinstance(value, list) else [value])]
        if any(set(v) & set("\t\n\r") for v in values):
            raise SystemExit(f"タブか改行を含む: {key}")
        lines.append("\t".join([key, *values]))
    (folder / "config.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(folder / "config.tsv")


if __name__ == "__main__":
    main()
