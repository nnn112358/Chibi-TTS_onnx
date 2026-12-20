# Author: @nnn112358
"""chibi-tts（日本語 TTS, 24 kHz）の ONNX Runtime + NumPy 最小推論パッケージ。"""
from . import vocoder
from .engine import MODELS, MODELS_INT8, ChibiTTS, TooLong
from .text import NothingToRead
from .vocoder import torch_randn, vocode, write_wav

__author__ = "@nnn112358"

__all__ = [
    "ChibiTTS",
    "MODELS",
    "MODELS_INT8",
    "NothingToRead",
    "TooLong",
    "torch_randn",
    "vocode",
    "vocoder",
    "write_wav",
]
