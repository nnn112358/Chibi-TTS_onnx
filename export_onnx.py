"""chibi-tts / chibi-yomi の重みを ONNX 4 本に書き出す（1 回だけ。ここだけ PyTorch と元のリポジトリを使う）。

  uv run --no-project --python 3.12 --with torch==2.12.0 --with numpy --with safetensors --with onnx --with onnxscript \
    python export_onnx.py --repos /path/to/repos --weights /path/to/chibi-weights

推論は 1 文ずつなので、バッチと詰め物のマスクは落とした。長さに依る処理（CTC、フレーム展開、波形の DSP）は chibi_onnx.py にある。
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

HERE = Path(__file__).resolve().parent


def run_stack(stack, x, rotary_table, rotate):
    """chibi_tts.model.Stack.forward からマスクを除いたもの。"""
    b, t, c = x.shape
    table = rotary_table(t, stack.width, x.device)
    for k in stack.blocks:
        a = k.attention
        q, key, v = a.qkv(k.norm1(x)).view(b, t, 3, a.heads, c // a.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rotate(q, table), rotate(key, table), v)
        x = x + a.out(y.transpose(1, 2).reshape(b, t, c))
        y = k.depthwise(k.norm2(x).transpose(1, 2)).transpose(1, 2)
        x = x + k.project(F.gelu(k.expand(y)))
    return stack.norm(x)


class TtsEncoder(nn.Module):
    """音素 → 隠れ状態 [1,N,192] と、長さの予測 [1,N,2]（log(1+フレーム数)、ポーズの有無）"""

    def __init__(self, m, rot):
        super().__init__()
        self.m, self.rot = m, rot

    def forward(self, tokens, stress, voice):
        m = self.m
        h = run_stack(m.encoder, m.tokens(tokens) + m.stress(stress) + m.voices(voice)[:, None], *self.rot)
        d = m.duration
        x = d.norm1(F.gelu(d.conv1(h.transpose(1, 2)).transpose(1, 2)))
        x = d.norm2(F.gelu(d.conv2(x.transpose(1, 2)).transpose(1, 2)))
        return h, d.out(x)


class TtsDecoder(nn.Module):
    """フレームに引き伸ばした隠れ状態 → 韻律 [1,T,3] とボコーダのフィルタ係数（調波 [1,T,98]、雑音 [1,T,36]）"""

    def __init__(self, m, rot):
        super().__init__()
        self.m, self.rot = m, rot

    def forward(self, frames, position, vowel, voice, pitch_range):
        m = self.m
        x = frames + m.frame_position(position) + m.frame_voices(voice)[:, None]
        h = run_stack(m.prosody_stack, x, *self.rot)
        p = m.prosody_head(h)
        pitch, voicing, energy = p[..., 0], p[..., 1], p[..., 2]
        voicing = torch.where(vowel, voicing.clamp_min(2.0), voicing)      # 母音はいつも有声
        on = (voicing > 0).to(p.dtype)
        mean = (pitch * on).sum(1, keepdim=True) / on.sum(1, keepdim=True).clamp_min(1)
        pitch = mean + (pitch - mean) * pitch_range
        condition = torch.stack((pitch.clamp(-2.0, 1.8), on, energy.clamp(-4.5, 3.0)), dim=-1)
        a = run_stack(m.acoustic_stack, h + m.prosody_projection(condition), *self.rot)
        return torch.stack((pitch, voicing, energy), dim=-1), m.vocoder.harmonic(a), m.vocoder.noise(a)


class YomiReader(nn.Module):
    """文字 → 文字の特徴 [1,T,256] と、各スロットのかな [1,6T]（CTC の最尤の番号）"""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, chars):
        m = self.m
        t = chars.shape[1]
        memory = m.encoder(m.embed(chars) + m.pos(torch.arange(t))[None])
        y = m.expand(memory).view(1, t, m.k, -1) + m.slot.weight[None, None]
        return memory, m.out(m.norm(m.slot_encoder(y.reshape(1, t * m.k, -1)))).argmax(-1)


class YomiAccent(nn.Module):
    """モーラと文字の特徴 → モーラごとの、下がり目・境界・長音（いずれも最尤の番号 [1,U]）"""

    def __init__(self, m):
        super().__init__()
        self.a = m.accent

    def forward(self, moras, memory):
        a = self.a
        y = a.norm(a.decoder(a.embed(moras) + a.pos(torch.arange(moras.shape[1]))[None], memory))
        return a.fall(y).argmax(-1), a.boundary(y).argmax(-1), a.long(y).argmax(-1)


def chunk_attention(path, rows):
    """注意 softmax(Q K^T) V の T×T の表を丸ごと作らず、Q を rows 行ずつ Scan で処理する形に書き換える。

    softmax は行ごとに独立なので結果は同じで、作業領域は T² から rows × T になる。"""
    model = onnx.load(str(path))
    g = model.graph
    made = {o: n for n in g.node for o in n.output}
    used = {}
    for n in g.node:
        for i in n.input:
            used.setdefault(i, []).append(n)
    shapes = {v.name: v.type.tensor_type.shape.dim for v in g.value_info}

    def const(name, value):
        g.initializer.append(numpy_helper.from_array(np.array(value, np.int64), name))
        return name
    size, zero, axis, last = const("chunk_rows", [rows]), const("chunk_0", [0]), const("chunk_axis", [2]), const("chunk_pad", [0, 0, 0, 0, 0, 0, 0])
    out, dropped, count = [], set(), 0
    for n in g.node:
        if n.op_type == "Softmax":
            scores, (product,) = made[n.input[0]], used[n.output[0]]
            assert scores.op_type == product.op_type == "MatMul" and product.input[0] == n.output[0] and len(used[scores.output[0]]) == 1
            dropped |= {id(scores), id(n), id(product)}
    for n in g.node:
        if id(n) not in dropped:
            out.append(n)
            continue
        if n.op_type != "MatMul" or made.get(n.input[0]) is None or made[n.input[0]].op_type != "Softmax":
            continue
        soft = made[n.input[0]]
        (q, k), v, p = made[soft.input[0]].input, n.input[1], f"chunk{count}_"
        heads, width = shapes[n.output[0]][1].dim_value, shapes[n.output[0]][3].dim_value
        assert heads and width
        body = helper.make_graph(
            [helper.make_node("MatMul", [p + "q", k], [p + "s"]), helper.make_node("Softmax", [p + "s"], [p + "w"], axis=-1),
             helper.make_node("MatMul", [p + "w", v], [p + "y"])], p + "body",
            [helper.make_tensor_value_info(p + "q", TensorProto.FLOAT, [1, heads, rows, width])],
            [helper.make_tensor_value_info(p + "y", TensorProto.FLOAT, [1, heads, rows, width])])
        split, join = const(p + "split", [1, heads, -1, rows, width]), const(p + "join", [1, heads, -1, width])
        node = helper.make_node
        out += [node("Shape", [q], [p + "t"], start=2, end=3),                       # T を rows の倍数になるまで 0 で埋める
                node("Neg", [p + "t"], [p + "neg"]), node("Mod", [p + "neg", size], [p + "more"]),
                node("Concat", [last, p + "more"], [p + "pads_"], axis=0),
                node("Gather", [p + "pads_", "chunk_order"], [p + "pads"]),
                node("Pad", [q, p + "pads"], [p + "padded"]), node("Reshape", [p + "padded", split], [p + "qs"]),
                node("Scan", [p + "qs"], [p + "ys"], body=body, num_scan_inputs=1, scan_input_axes=[2], scan_output_axes=[2]),
                node("Reshape", [p + "ys", join], [p + "joined"]),
                node("Slice", [p + "joined", zero, p + "t", axis], [n.output[0]])]
        count += 1
    const("chunk_order", [0, 1, 2, 3, 4, 5, 7, 6])      # 埋める量を軸 2 の終わりに置く
    del g.node[:]
    g.node.extend(out)
    gone = {o for n in made.values() if id(n) in dropped for o in n.output} - {o for n in out for o in n.output}
    keep = [v for v in g.value_info if v.name not in gone]
    del g.value_info[:]
    g.value_info.extend(keep)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(path))
    return count


def export(model, args, path, inputs, outputs, dynamic, rows):
    program = torch.onnx.export(model.eval(), args, input_names=inputs, output_names=outputs, dynamic_shapes=dynamic,
                                opset_version=20, dynamo=True, external_data=False, verbose=False)
    program.save(str(path), external_data=False)
    count = chunk_attention(path, rows)
    print(f"{path.name}: 注意 {count} 個を {rows} 行ずつに分割、{path.stat().st_size / 1e6:.1f} MB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repos", type=Path, required=True, help="chibi-tts と chibi-yomi の clone がある場所")
    p.add_argument("--weights", type=Path, required=True, help="tts/ と yomi/ に Hugging Face の重みがある場所")
    p.add_argument("--out", type=Path, default=HERE / "models")
    p.add_argument("--attention-rows", type=int, default=64, help="注意を一度に何行ずつ計算するか（小さいほど省メモリ）")
    a = p.parse_args()
    sys.path[:0] = [str(a.repos / "chibi-tts/src"), str(a.repos / "chibi-yomi/src")]
    import chibi_yomi
    from chibi_tts.infer import load
    from chibi_tts.model import rotary_table, rotate
    from chibi_tts.text import SYMBOLS
    torch.backends.mha.set_fastpath_enabled(False)
    a.out.mkdir(parents=True, exist_ok=True)
    tts, reader = load(a.weights / "tts"), chibi_yomi.load(a.weights / "yomi")
    yomi, c, rot = reader.model, tts.config, (rotary_table, rotate)
    N, T, C, U = (torch.export.Dim(n, min=1, max=m) for n, m in
                  (("tokens", c.max_tokens), ("frames", c.max_frames), ("chars", yomi.pos.num_embeddings),
                   ("moras", yomi.accent.pos.num_embeddings)))
    voice = torch.zeros(1, dtype=torch.long)
    with torch.no_grad():
        export(TtsEncoder(tts, rot), (torch.ones(1, 23, dtype=torch.long), torch.ones(1, 23, dtype=torch.long), voice),
               a.out / "tts_encoder.onnx", ["tokens", "stress", "voice"], ["hidden", "duration"], ({1: N}, {1: N}, None), a.attention_rows)
        export(TtsDecoder(tts, rot), (torch.randn(1, 57, c.channels), torch.rand(1, 57, 3), torch.rand(1, 57) > 0.5, voice, torch.ones(1)),
               a.out / "tts_decoder.onnx", ["frames", "position", "vowel", "voice", "pitch_range"], ["prosody", "harmonic", "noise"],
               ({1: T}, {1: T}, {1: T}, None, None), a.attention_rows)
        export(YomiReader(yomi), (torch.ones(1, 17, dtype=torch.long),), a.out / "yomi_reader.onnx", ["chars"], ["memory", "kana"], ({1: C},), a.attention_rows)
        export(YomiAccent(yomi), (torch.ones(1, 19, dtype=torch.long), torch.randn(1, 17, yomi.pos.embedding_dim)),
               a.out / "yomi_accent.onnx", ["moras", "memory"], ["fall", "boundary", "long"], ({1: U}, {1: C}), a.attention_rows)
    keep = ("sample_rate", "hop", "f0_min", "f0_max", "synth_fft", "synth_hop", "noise_fft", "noise_hop", "cep_causal", "cep_anti",
            "noise_cep", "harmonic_limit", "phase_noise", "phase_noise_start", "phase_noise_full", "phase_noise_smooth", "max_tokens",
            "max_frames", "pitch_reference_hz", "voices")
    config = {"tts": {k: getattr(c, k) for k in keep} | {"symbols": SYMBOLS},
              "yomi": {k: reader.config[k] for k in ("chars", "tokens", "moras", "boundaries", "max_chars", "accent_max_moras")}}
    (a.out / "config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(a.weights / "yomi/words.tsv", a.out / "words.tsv")


if __name__ == "__main__":
    main()
