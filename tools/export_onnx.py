# Author: @nnn112358
"""chibi-tts / chibi-yomi の公式重みを ONNX 4 本へエクスポートする（初回のみ。PyTorch が必要）。

  uv run --no-project --python 3.12 \\
    --with torch==2.12.0 --with numpy --with safetensors --with onnx --with onnxscript \\
    python tools/export_onnx.py --repos /path/to/repos --weights /path/to/chibi-weights

推論は 1 文単位のためバッチ・パディングマスクを省き、Attention は Scan で rows 行ずつ分割計算する。
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent


def _run_stack(stack, x, rotary_table, rotate):
    """chibi_tts.model.Stack.forward（パディングマスクなし）。"""
    batch, steps, channels = x.shape
    table = rotary_table(steps, stack.width, x.device)
    for block in stack.blocks:
        attn = block.attention
        qkv = attn.qkv(block.norm1(x)).view(batch, steps, 3, attn.heads, channels // attn.heads)
        q, key, val = qkv.permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rotate(q, table), rotate(key, table), val)
        x = x + attn.out(y.transpose(1, 2).reshape(batch, steps, channels))
        y = block.depthwise(block.norm2(x).transpose(1, 2)).transpose(1, 2)
        x = x + block.project(F.gelu(block.expand(y)))
    return stack.norm(x)


class TtsEncoder(nn.Module):
    """音素列 → 隠れ状態 [1, N, 192] と継続長予測 [1, N, 2]。"""

    def __init__(self, model, rot):
        super().__init__()
        self.model = model
        self.rot = rot

    def forward(self, tokens, stress, voice):
        m = self.model
        hidden = _run_stack(m.encoder, m.tokens(tokens) + m.stress(stress) + m.voices(voice)[:, None], *self.rot)
        dur = m.duration
        x = dur.norm1(F.gelu(dur.conv1(hidden.transpose(1, 2)).transpose(1, 2)))
        x = dur.norm2(F.gelu(dur.conv2(x.transpose(1, 2)).transpose(1, 2)))
        return hidden, dur.out(x)


class TtsDecoder(nn.Module):
    """フレーム展開済み隠れ状態 → 韻律 [1, T, 3]・調波 [1, T, 98]・雑音 [1, T, 36]。"""

    def __init__(self, model, rot):
        super().__init__()
        self.model = model
        self.rot = rot

    def forward(self, frames, position, vowel, voice, pitch_range):
        m = self.model
        x = frames + m.frame_position(position) + m.frame_voices(voice)[:, None]
        hidden = _run_stack(m.prosody_stack, x, *self.rot)

        prosody = m.prosody_head(hidden)
        pitch, voicing, energy = prosody[..., 0], prosody[..., 1], prosody[..., 2]
        voicing = torch.where(vowel, voicing.clamp_min(2.0), voicing)
        voiced = (voicing > 0).to(prosody.dtype)
        mean_pitch = (pitch * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
        pitch = mean_pitch + (pitch - mean_pitch) * pitch_range

        cond = torch.stack((pitch.clamp(-2.0, 1.8), voiced, energy.clamp(-4.5, 3.0)), dim=-1)
        acoustic = _run_stack(m.acoustic_stack, hidden + m.prosody_projection(cond), *self.rot)
        return (
            torch.stack((pitch, voicing, energy), dim=-1),
            m.vocoder.harmonic(acoustic),
            m.vocoder.noise(acoustic),
        )


class YomiReader(nn.Module):
    """文字 ID 列 → 文字特徴 [1, C, 256] と CTC 最尤スロット [1, 6C]。"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, chars):
        m = self.model
        length = chars.shape[1]
        memory = m.encoder(m.embed(chars) + m.pos(torch.arange(length))[None])
        slots = m.expand(memory).view(1, length, m.k, -1) + m.slot.weight[None, None]
        logits = m.out(m.norm(m.slot_encoder(slots.reshape(1, length * m.k, -1))))
        return memory, logits.argmax(-1)


class YomiAccent(nn.Module):
    """モーラ列・文字特徴 → 下がり目・境界・長音（各 [1, U]）。"""

    def __init__(self, model):
        super().__init__()
        self.accent = model.accent

    def forward(self, moras, memory):
        a = self.accent
        hidden = a.norm(a.decoder(a.embed(moras) + a.pos(torch.arange(moras.shape[1]))[None], memory))
        return a.fall(hidden).argmax(-1), a.boundary(hidden).argmax(-1), a.long(hidden).argmax(-1)


def chunk_attention(path: Path, rows: int) -> int:
    """softmax(Q K^T) V を rows 行ごとの Scan に書き換え、中間メモリを O(T^2) から O(rows * T) に抑える。"""
    model = onnx.load(str(path))
    graph = model.graph
    producer = {out: node for node in graph.node for out in node.output}
    consumers: dict[str, list] = {}
    for node in graph.node:
        for inp in node.input:
            consumers.setdefault(inp, []).append(node)
    shapes = {v.name: v.type.tensor_type.shape.dim for v in graph.value_info}

    def add_const(name: str, value: list[int]) -> str:
        graph.initializer.append(numpy_helper.from_array(np.array(value, np.int64), name))
        return name

    c_rows = add_const("chunk_rows", [rows])
    c_zero = add_const("chunk_0", [0])
    c_axis = add_const("chunk_axis", [2])
    c_pad = add_const("chunk_pad", [0, 0, 0, 0, 0, 0, 0])

    replaced: set[int] = set()
    for node in graph.node:
        if node.op_type == "Softmax":
            scores = producer[node.input[0]]
            (product,) = consumers[node.output[0]]
            assert (
                scores.op_type == "MatMul"
                and product.op_type == "MatMul"
                and product.input[0] == node.output[0]
                and len(consumers[scores.output[0]]) == 1
            )
            replaced |= {id(scores), id(node), id(product)}

    new_nodes = []
    count = 0
    for node in graph.node:
        if id(node) not in replaced:
            new_nodes.append(node)
            continue
        if node.op_type != "MatMul" or producer.get(node.input[0]) is None or producer[node.input[0]].op_type != "Softmax":
            continue

        soft = producer[node.input[0]]
        q, k = producer[soft.input[0]].input
        v = node.input[1]
        prefix = f"chunk{count}_"
        heads = shapes[node.output[0]][1].dim_value
        width = shapes[node.output[0]][3].dim_value
        assert heads and width

        body = helper.make_graph(
            [
                helper.make_node("MatMul", [prefix + "q", k], [prefix + "s"]),
                helper.make_node("Softmax", [prefix + "s"], [prefix + "w"], axis=-1),
                helper.make_node("MatMul", [prefix + "w", v], [prefix + "y"]),
            ],
            prefix + "body",
            [helper.make_tensor_value_info(prefix + "q", TensorProto.FLOAT, [1, heads, rows, width])],
            [helper.make_tensor_value_info(prefix + "y", TensorProto.FLOAT, [1, heads, rows, width])],
        )
        split = add_const(prefix + "split", [1, heads, -1, rows, width])
        join = add_const(prefix + "join", [1, heads, -1, width])

        mk = helper.make_node
        new_nodes.extend([
            mk("Shape", [q], [prefix + "t"], start=2, end=3),
            mk("Neg", [prefix + "t"], [prefix + "neg"]),
            mk("Mod", [prefix + "neg", c_rows], [prefix + "more"]),
            mk("Concat", [c_pad, prefix + "more"], [prefix + "pads_"], axis=0),
            mk("Gather", [prefix + "pads_", "chunk_order"], [prefix + "pads"]),
            mk("Pad", [q, prefix + "pads"], [prefix + "padded"]),
            mk("Reshape", [prefix + "padded", split], [prefix + "qs"]),
            mk("Scan", [prefix + "qs"], [prefix + "ys"], body=body, num_scan_inputs=1, scan_input_axes=[2], scan_output_axes=[2]),
            mk("Reshape", [prefix + "ys", join], [prefix + "joined"]),
            mk("Slice", [prefix + "joined", c_zero, prefix + "t", c_axis], [node.output[0]]),
        ])
        count += 1

    add_const("chunk_order", [0, 1, 2, 3, 4, 5, 7, 6])
    del graph.node[:]
    graph.node.extend(new_nodes)

    removed_tensors = {o for n in producer.values() if id(n) in replaced for o in n.output} - {
        o for n in new_nodes for o in n.output
    }
    kept_info = [v for v in graph.value_info if v.name not in removed_tensors]
    del graph.value_info[:]
    graph.value_info.extend(kept_info)

    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(path))
    return count


def export_model(module, args, path: Path, inputs: list[str], outputs: list[str], dynamic: tuple, rows: int):
    program = torch.onnx.export(
        module.eval(),
        args,
        input_names=inputs,
        output_names=outputs,
        dynamic_shapes=dynamic,
        opset_version=20,
        dynamo=True,
        external_data=False,
        verbose=False,
    )
    program.save(str(path), external_data=False)
    count = chunk_attention(path, rows)
    print(f"{path.name}: Attention {count} 個を {rows} 行分割 ({path.stat().st_size / 1e6:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="chibi-tts / chibi-yomi の公式重みを ONNX 4 本に変換")
    parser.add_argument("--repos", type=Path, required=True, help="chibi-tts / chibi-yomi の clone 先ディレクトリ")
    parser.add_argument("--weights", type=Path, required=True, help="tts/・yomi/ の公式重みディレクトリ")
    parser.add_argument("--out", type=Path, default=ROOT / "models", help="出力先ディレクトリ")
    parser.add_argument("--attention-rows", type=int, default=64, help="Attention の分割行数（小さいほど省メモリ）")
    args = parser.parse_args()

    sys.path[:0] = [str(args.repos / "chibi-tts/src"), str(args.repos / "chibi-yomi/src")]
    import chibi_yomi
    from chibi_tts.infer import load
    from chibi_tts.model import rotary_table, rotate
    from chibi_tts.text import SYMBOLS

    torch.backends.mha.set_fastpath_enabled(False)
    args.out.mkdir(parents=True, exist_ok=True)

    tts = load(args.weights / "tts")
    reader = chibi_yomi.load(args.weights / "yomi")
    yomi = reader.model
    cfg = tts.config
    rot = (rotary_table, rotate)

    dim_tokens = torch.export.Dim("tokens", min=1, max=cfg.max_tokens)
    dim_frames = torch.export.Dim("frames", min=1, max=cfg.max_frames)
    dim_chars = torch.export.Dim("chars", min=1, max=yomi.pos.num_embeddings)
    dim_moras = torch.export.Dim("moras", min=1, max=yomi.accent.pos.num_embeddings)
    voice = torch.zeros(1, dtype=torch.long)

    with torch.no_grad():
        export_model(
            TtsEncoder(tts, rot),
            (torch.ones(1, 23, dtype=torch.long), torch.ones(1, 23, dtype=torch.long), voice),
            args.out / "tts_encoder.onnx",
            ["tokens", "stress", "voice"],
            ["hidden", "duration"],
            ({1: dim_tokens}, {1: dim_tokens}, None),
            args.attention_rows,
        )
        export_model(
            TtsDecoder(tts, rot),
            (torch.randn(1, 57, cfg.channels), torch.rand(1, 57, 3), torch.rand(1, 57) > 0.5, voice, torch.ones(1)),
            args.out / "tts_decoder.onnx",
            ["frames", "position", "vowel", "voice", "pitch_range"],
            ["prosody", "harmonic", "noise"],
            ({1: dim_frames}, {1: dim_frames}, {1: dim_frames}, None, None),
            args.attention_rows,
        )
        export_model(
            YomiReader(yomi),
            (torch.ones(1, 17, dtype=torch.long),),
            args.out / "yomi_reader.onnx",
            ["chars"],
            ["memory", "kana"],
            ({1: dim_chars},),
            args.attention_rows,
        )
        export_model(
            YomiAccent(yomi),
            (torch.ones(1, 19, dtype=torch.long), torch.randn(1, 17, yomi.pos.embedding_dim)),
            args.out / "yomi_accent.onnx",
            ["moras", "memory"],
            ["fall", "boundary", "long"],
            ({1: dim_moras}, {1: dim_chars}),
            args.attention_rows,
        )

    tts_keys = (
        "sample_rate", "hop", "f0_min", "f0_max", "synth_fft", "synth_hop", "noise_fft", "noise_hop",
        "cep_causal", "cep_anti", "noise_cep", "harmonic_limit", "phase_noise", "phase_noise_start",
        "phase_noise_full", "phase_noise_smooth", "max_tokens", "max_frames", "pitch_reference_hz", "voices",
    )
    yomi_keys = ("chars", "tokens", "moras", "boundaries", "max_chars", "accent_max_moras")
    config = {
        "tts": {k: getattr(cfg, k) for k in tts_keys} | {"symbols": SYMBOLS},
        "yomi": {k: reader.config[k] for k in yomi_keys},
    }
    (args.out / "config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(args.weights / "yomi/words.tsv", args.out / "words.tsv")


if __name__ == "__main__":
    main()
