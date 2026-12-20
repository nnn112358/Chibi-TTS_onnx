# Author: @nnn112358
"""ONNX Runtime による ChibiTTS 推論エンジン本体。"""
import ctypes
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort

from . import text as text_
from . import vocoder

F32 = np.float32
REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS = REPO_ROOT / "models"
MODELS_INT8 = REPO_ROOT / "models_int8"

PEAK_AMPLITUDE = 0.99
TOKEN_MARGIN = 12


class TooLong(ValueError):
    """1 回で合成できる上限を超えた（speak_stream が文を分割して再試行する）。"""


def _expand_positions(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """音素ごとのフレーム長から、各フレームの対応音素 index と音素内相対位置特徴 [T, 3] を作る。"""
    owner = np.repeat(np.arange(len(frames)), frames)
    owned = frames[owner].astype(F32)
    starts = np.cumsum(frames) - frames
    offset = (np.arange(len(owner)) - starts[owner]).astype(F32)
    relative = (offset + F32(0.5)) / owned
    position = np.stack((relative, 1 - relative, np.log1p(owned) / 4), axis=-1)
    return owner, position


class ChibiTTS:
    def __init__(self, models: Path | str = MODELS, threads: int = 0, low_memory: bool = False):
        """ONNX モデル 4 本と辞書を読み込む。

        low_memory=True の場合、glibc の M_MMAP_THRESHOLD を 1 MiB に下げて空きメモリを即時返却する（Linux 専用）。
        """
        if low_memory:
            try:
                ctypes.CDLL(None).mallopt(-3, 1 << 20)
            except (AttributeError, OSError, TypeError):
                pass

        models_dir = Path(models)
        config = json.loads((models_dir / "config.json").read_text(encoding="utf-8"))
        self.config = config["tts"]
        self.yomi = config["yomi"]
        if tuple(self.config["symbols"]) != text_.SYMBOLS:
            raise ValueError("config.json の記号表が text.py と一致しません")

        self.voices = self.config["voices"]
        self.sample_rate = self.config["sample_rate"]
        self.chars = {c: i for i, c in enumerate(self.yomi["chars"])}
        self.moras = {m: i for i, m in enumerate(self.yomi["moras"])}

        word_lines = (models_dir / "words.tsv").read_text(encoding="utf-8").splitlines()[1:]
        self.words = dict(line.split("\t") for line in word_lines)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads  # 0 は onnxruntime の自動設定
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_reuse = False

        def load_session(name: str) -> ort.InferenceSession:
            return ort.InferenceSession(str(models_dir / f"{name}.onnx"), opts, providers=["CPUExecutionProvider"])

        self.yomi_reader = load_session("yomi_reader")
        self.yomi_accent = load_session("yomi_accent")
        self.tts_encoder = load_session("tts_encoder")
        self.tts_decoder = load_session("tts_decoder")

    def read(self, text: str) -> tuple[str, list[str], list[int]]:
        """1 文の日本語テキスト → (アクセント付き読み, 音素列, ピッチ列)。"""
        yomi = self.yomi
        normalized = text_.substitute(text_.normalize(text), self.words)
        if len(normalized) > yomi["max_chars"]:
            raise TooLong(f"{len(normalized)} 文字")

        unk_char = self.chars["<unk>"]
        char_ids = np.array([[self.chars.get(c, unk_char) for c in normalized]], np.int64)
        memory, best = self.yomi_reader.run(None, {"chars": char_ids})
        best = best[0]

        # CTC デコード（空白 0 と連続重複を除去）
        fresh = (best != 0) & (best != np.concatenate(([0], best[:-1])))
        kana = "".join(yomi["tokens"][i] for i in best[fresh])
        moras = text_.split_moras(kana)
        if not moras:
            raise text_.NothingToRead("nothing to read")
        if len(moras) > yomi["accent_max_moras"]:
            raise TooLong(f"{len(moras)} モーラ")

        unk_mora = self.moras["<unk>"]
        mora_ids = np.array([[self.moras.get(m, unk_mora) for m in moras]], np.int64)
        fall, boundary, long_vowel = (
            v[0].tolist() for v in self.yomi_accent.run(None, {"moras": mora_ids, "memory": memory})
        )
        tokens = text_.assemble(moras, fall, boundary, yomi["boundaries"])
        symbols, pitch = text_.layer1(normalized, tokens, [bool(v) for v in long_vowel])
        return tokens, symbols, pitch

    def synthesize(self, *args, **options) -> np.ndarray:
        """音素列・ピッチ列 → 波形（1 文、float32）。"""
        return np.concatenate(list(self.synthesize_stream(*args, **options)))

    def synthesize_stream(
        self,
        symbols: list[str],
        pitch: list[int],
        voice: str,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        pitch_range: float = 1.0,
        seed: int = 0,
    ):
        """音素列・ピッチ列 → 波形ブロックを順に返す generator（1 文）。"""
        cfg = self.config
        if not 0.25 <= speed <= 4 or not math.isfinite(pitch_shift) or not 0 <= pitch_range <= 3:
            raise ValueError("speed は 0.25〜4、pitch_shift は有限値、pitch_range は 0〜3 で指定してください")

        devoiced = np.array(text_.devoice(symbols, pitch))
        if len(devoiced) > cfg["max_tokens"] - TOKEN_MARGIN:
            raise TooLong(f"{len(devoiced)} 音素")

        token_ids = np.array([[text_.SYMBOL_TO_ID[s] for s in devoiced]], np.int64)
        stress = np.array([pitch], np.int64)
        speaker = np.array([self.voices.index(voice)], np.int64)
        hidden, duration = self.tts_encoder.run(None, {"tokens": token_ids, "stress": stress, "voice": speaker})

        log_frames, pause = duration[0].T
        frames = np.maximum(np.round(np.expm1(np.clip(log_frames, 0, math.log1p(400))) / F32(speed)), 1).astype(np.int64)
        is_edge = np.isin(devoiced, (text_.BOS, text_.EOS))
        keep_mask = is_edge | np.isin(devoiced, text_.PHONES) | (pause > 0)
        frames[~keep_mask] = 0

        total_frames = int(frames.sum())
        if total_frames > cfg["max_frames"]:
            raise TooLong(f"{total_frames} フレーム")

        owner, position = _expand_positions(frames)
        vowel_mask = np.isin(devoiced, text_.VOWELS)[owner][None]
        prosody, harmonic, noise = self.tts_decoder.run(
            None,
            {
                "frames": hidden[:, owner],
                "position": position[None],
                "vowel": vowel_mask,
                "voice": speaker,
                "pitch_range": np.array([pitch_range], F32),
            },
        )

        f0 = np.clip(F32(cfg["pitch_reference_hz"]) * np.exp(prosody[0, :, 0] + F32(pitch_shift)), cfg["f0_min"], cfg["f0_max"])
        lead = int(frames[0]) if is_edge[0] else 0
        trail = int(frames[-1]) if is_edge[-1] else 0
        total_samples = total_frames * cfg["hop"]
        phase_depth = cfg["phase_noise"][speaker[0]]

        def blocks():
            offset = 0
            for wave in vocoder.vocode(cfg, f0, harmonic[0], noise[0], seed, phase_depth):
                gain = vocoder.edge_gain(lead, trail, total_samples, cfg["hop"], offset, offset + len(wave))
                yield (wave * gain).astype(F32)
                offset += len(wave)

        return blocks()

    def speak(self, text: str, *args, **options) -> np.ndarray:
        """任意の長さのテキスト → 波形（ピークが 0.99 を超える場合は正規化）。"""
        wave = np.concatenate(list(self.speak_stream(text, *args, **options)))
        peak = float(np.abs(wave).max())
        return wave * F32(PEAK_AMPLITUDE / peak) if peak > PEAK_AMPLITUDE else wave

    def speak_stream(
        self,
        text: str,
        voice: str = "yamato",
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        pitch_range: float = 1.0,
        seed: int = 0,
    ):
        """任意の長さのテキスト → 波形ブロックを順に返す generator（長文は自動分割）。"""
        if voice not in self.voices:
            raise ValueError(f"voice は {', '.join(self.voices)} から選択してください: {voice!r}")

        stack = text_.sentences(text_.finished(text))[::-1]
        count = 0
        while stack:
            piece = stack.pop()
            try:
                _, symbols, pitch = self.read(piece)
                blocks = self.synthesize_stream(symbols, pitch, voice, speed, pitch_shift, pitch_range, seed + count)
            except text_.NothingToRead:
                continue
            except TooLong:
                parts = text_.shorter(piece)
                if not parts:
                    raise
                stack.extend(parts[::-1])
                continue
            count += 1
            yield from blocks

        if not count:
            raise text_.NothingToRead("読める文がありません")
