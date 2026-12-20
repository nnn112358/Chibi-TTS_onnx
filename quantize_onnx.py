"""models/（fp32 の ONNX）の重みを、chibi-runtime が配布する int8 の GGUF の値に差し替えて models_int8/ を作る（PyTorch は要らない）。

  uv run --no-project --with onnx --with numpy python quantize_onnx.py --weights /path/to/chibi-weights

使うファイル（Hugging Face）:
  simulacra-inc/chibi-tts   chibi-runtime/chibi-tts-int8.gguf   → <weights>/tts/chibi-runtime/
  simulacra-inc/chibi-yomi  chibi-runtime/chibi-yomi-int8.gguf  → <weights>/yomi/chibi-runtime/

GGUF の Q8_0（入力側 32 個ごとに倍率 1 つ、値は −127〜127）は onnxruntime の MatMulNBits（bits=8, block_size=32）と同じ構造なので、
量子化し直さず、公式の int8 値をそのまま移す。どの行列がどの重みかは、fp32 の値との差が丸めの範囲に収まることで決める。
"""
import argparse
import shutil
import struct
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

HERE = Path(__file__).resolve().parent
BLOCK = 32
Q8_0 = np.dtype([("scale", "<f2"), ("q", "i1", BLOCK)])


def read_gguf(path):
    """→ {名前: fp32 の配列、または (int8 [出力, 入力], 倍率 [出力, 入力/32])}"""
    data, at = Path(path).read_bytes(), 0

    def take(fmt):
        nonlocal at
        value, = struct.unpack_from("<" + fmt, data, at)
        at += struct.calcsize("<" + fmt)
        return value

    def string():
        nonlocal at
        n = take("Q")
        at += n
        return data[at - n:at].decode()

    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            kind, n = take("I"), take("Q")
            return [value(kind) for _ in range(n)]
        return take({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[kind])

    if take("I") != 0x46554747 or take("I") != 3:
        raise ValueError(f"{path} は GGUF v3 ではない")
    tensors, keys = take("Q"), take("Q")
    meta = {}
    for _ in range(keys):
        name = string()
        meta[name] = value(take("I"))
    table = [(string(), [take("Q") for _ in range(take("I"))][::-1], take("I"), take("Q")) for _ in range(tensors)]
    align = meta.get("general.alignment", 32)
    base, out = (at + align - 1) // align * align, {}
    for name, shape, kind, offset in table:
        count = int(np.prod(shape))
        if kind == 0:
            out[name] = np.frombuffer(data, "<f4", count, base + offset).reshape(shape)
        elif kind == 8:
            raw = np.frombuffer(data, Q8_0, count // BLOCK, base + offset)
            out[name] = raw["q"].reshape(shape), raw["scale"].astype(np.float32).reshape(*shape[:-1], -1)
        else:
            raise ValueError(f"{name}: 型 {kind} は読めない（float32 と Q8_0 だけ）")
    return out


def dequantize(tensor):
    if not isinstance(tensor, tuple):
        return tensor
    q, scale = tensor
    return (q.reshape(*scale.shape, BLOCK) * scale[..., None]).reshape(q.shape).astype(np.float32)


class Rewriter:
    def __init__(self, path, tensors, level):
        self.model, self.level = onnx.load(str(path)), level
        self.graph = self.model.graph
        self.weights = {t.name: numpy_helper.to_array(t) for t in self.graph.initializer}
        # 照合に使う、int8 の行列の一覧。q・k・v をまとめた行列は、q と kv に分けて使われることもある
        self.known = []
        for name, t in tensors.items():
            if isinstance(t, tuple):
                self.known.append((name, *t))
                if "in_proj" in name:
                    n = len(t[0]) // 3
                    self.known += [(f"{name}[{a}:{b}]", t[0][a:b], t[1][a:b]) for a, b in ((0, n), (n, 3 * n))]
        self.rank = {v.name: len(v.type.tensor_type.shape.dim) for v in self.graph.value_info}
        self.used, self.new = {}, []

    def find(self, w):
        """fp32 の行列 [出力, 入力] に対応する int8 の (名前, 値, 倍率)。"""
        for name, q, scale in self.known:
            if q.shape == w.shape:
                # 倍率が float16 に丸めてあるので、半目盛りに加えて 127 × 丸め誤差まで許す
                if (np.abs(dequantize((q, scale)) - w).reshape(*scale.shape, BLOCK).max(-1) <= scale * 0.6 + 1e-7).all():
                    return name, q, scale
        return None

    def add(self, name, array):
        self.new.append(numpy_helper.from_array(array, name))
        return name

    def matmul(self, x, w, out, key):
        """x · wᵀ（w は [出力, 入力]）を MatMulNBits に。"""
        name, q, scale = w
        self.used[name] = True
        n, k = q.shape
        b = self.add(key + "_q8", (q.astype(np.int16) + 128).astype(np.uint8).reshape(n, k // BLOCK, BLOCK))      # 零点は既定の 128
        s = self.add(key + "_scale", scale.reshape(-1))
        return helper.make_node("MatMulNBits", [x, b, s], [out], domain="com.microsoft", K=k, N=n, bits=8, block_size=BLOCK,
                                accuracy_level=self.level)

    def split_weights(self):
        """Split（と後に続く Transpose）で切り出す重みを、ただの定数に畳む。"""
        nodes = []
        for n in self.graph.node:
            if n.op_type == "Split" and n.input[0] in self.weights:
                sizes = self.weights[n.input[1]]
                for name, part in zip(n.output, np.split(self.weights[n.input[0]], np.cumsum(sizes)[:-1], axis=0)):
                    self.weights[name] = part
            elif n.op_type == "Transpose" and n.input[0] in self.weights:
                self.weights[n.output[0]] = self.weights[n.input[0]].transpose(helper.get_attribute_value(n.attribute[0]))
            else:
                nodes.append(n)
        return nodes

    def run(self):
        out = []
        for n in self.split_weights():
            w = self.weights.get(n.input[1]) if len(n.input) > 1 else None
            if n.op_type == "MatMul" and w is not None and w.ndim == 2 and (found := self.find(w.T)):
                out.append(self.matmul(n.input[0], found, n.output[0], n.output[0]))
            elif n.op_type == "Gemm" and w is not None and (found := self.find(w)):
                attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
                assert attrs.get("transB") == 1 and not attrs.get("transA") and attrs.get("alpha", 1) == attrs.get("beta", 1) == 1
                out += [self.matmul(n.input[0], found, n.output[0] + "_mm", n.output[0]), helper.make_node("Add", [n.output[0] + "_mm", n.input[2]], [n.output[0]])]
            elif n.op_type == "Gather" and n.input[0] in self.weights and self.weights[n.input[0]].ndim == 2 and (found := self.find(self.weights[n.input[0]])):
                # 埋め込み: 選んだ行だけ fp32 に戻す
                name, q, scale = found
                self.used[name] = True
                p, node = n.output[0] + "_", helper.make_node
                out += [node("Gather", [self.add(p + "q8", q.reshape(*scale.shape, BLOCK)), n.input[1]], [p + "q"], axis=0),
                        node("Gather", [self.add(p + "scale", scale[..., None]), n.input[1]], [p + "s"], axis=0),
                        node("Cast", [p + "q"], [p + "f"], to=onnx.TensorProto.FLOAT), node("Mul", [p + "f", p + "s"], [p + "m"]),
                        node("Reshape", [p + "m", self.add(p + "shape", np.array([0] * (self.rank[n.output[0]] - 1) + [-1], np.int64))], [n.output[0]])]
            elif n.op_type == "Conv" and w is not None and (found := self.find(w.transpose(0, 2, 1).reshape(len(w), -1))):
                # 継続長予測器の畳み込み（計 0.4 MB）: 値は int8 のものを使い、fp32 のまま畳み込む
                name, q, scale = found
                self.used[name] = True
                value = dequantize((q, scale)).reshape(w.shape[0], w.shape[2], w.shape[1]).transpose(0, 2, 1)
                n.input[1] = self.add(n.output[0] + "_w", np.ascontiguousarray(value))
                out.append(n)
            elif n.op_type == "Add" and w is not None and w.ndim == 4 and (found := self.find(w.reshape(-1, w.shape[-1]))):
                self.used[found[0]] = True      # スロットの埋め込み（6 × 256）も値だけ差し替える
                n.input[1] = self.add(n.output[0] + "_w", dequantize(found[1:]).reshape(w.shape))
                out.append(n)
            else:
                out.append(n)
        needed = {i for n in out for i in n.input} | {i for n in out for a in n.attribute if a.type == onnx.AttributeProto.GRAPH for m in a.g.node for i in m.input}
        have = {t.name for t in self.graph.initializer}
        keep = [t for t in self.graph.initializer if t.name in needed] + self.new
        keep += [numpy_helper.from_array(np.ascontiguousarray(a), k) for k, a in self.weights.items() if k in needed and k not in have]
        del self.graph.node[:], self.graph.initializer[:], self.graph.value_info[:]
        self.graph.node.extend(out)
        self.graph.initializer.extend(keep)
        if not any(o.domain == "com.microsoft" for o in self.model.opset_import):
            self.model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
        return self.model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True, help="tts/ と yomi/ に Hugging Face のファイルがある場所")
    p.add_argument("--models", type=Path, default=HERE / "models")
    p.add_argument("--out", type=Path, default=HERE / "models_int8")
    for kind, level, why in (("tts", 1, "声。1 なら公式の int8 と波形まで一致する"), ("yomi", 4, "読み。4 は 1 の 2 倍速く、読みの違いは増えない")):
        p.add_argument(f"--{kind}-level", type=int, default=level, choices=(1, 4), help=why + "（1: 重みだけ int8 で計算は fp32、4: 入力も int8 にして整数で計算）")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for kind, names in (("tts", ("tts_encoder", "tts_decoder")), ("yomi", ("yomi_reader", "yomi_accent"))):
        tensors, used = read_gguf(a.weights / kind / f"chibi-runtime/chibi-{kind}-int8.gguf"), set()
        for name in names:
            r = Rewriter(a.models / f"{name}.onnx", tensors, vars(a)[f"{kind}_level"])
            onnx.save(r.run(), str(a.out / f"{name}.onnx"))
            used |= {u.split("[")[0] for u in r.used}
            print(f"{name}.onnx: int8 の行列 {len(r.used)} 個、{(a.models / f'{name}.onnx').stat().st_size / 1e6:.1f} → {(a.out / f'{name}.onnx').stat().st_size / 1e6:.1f} MB")
        left = {k for k, t in tensors.items() if isinstance(t, tuple)} - used
        if left:
            raise SystemExit(f"ONNX の中に見つからない int8 の重みがある: {sorted(left)}")
    for name in ("config.json", "words.tsv"):
        shutil.copyfile(a.models / name, a.out / name)


if __name__ == "__main__":
    main()
