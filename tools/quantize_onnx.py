# Author: @nnn112358
"""fp32 の ONNX（models/）に公式 int8 GGUF の重みを移し替え、models_int8/ を生成する（PyTorch 不要）。

  uv run --no-project --with onnx --with numpy \\
    python tools/quantize_onnx.py --weights /path/to/chibi-weights

必要な公式 GGUF（Hugging Face）:
  simulacra-inc/chibi-tts   chibi-runtime/chibi-tts-int8.gguf   → <weights>/tts/chibi-runtime/
  simulacra-inc/chibi-yomi  chibi-runtime/chibi-yomi-int8.gguf  → <weights>/yomi/chibi-runtime/

GGUF の Q8_0（block_size=32）は onnxruntime の MatMulNBits（bits=8, block_size=32）と構造が一致するため、
再量子化せず公式の int8 値をそのまま転写する。
"""
import argparse
import shutil
import struct
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
BLOCK = 32
Q8_0 = np.dtype([("scale", "<f2"), ("q", "i1", BLOCK)])
GGUF_MAGIC = 0x46554747
_SCALAR_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_gguf(path: Path | str) -> dict:
    """GGUF v3 を読み込み {名前: fp32 配列 または (int8 配列, scale 配列)} を返す。"""
    data = Path(path).read_bytes()
    pos = 0

    def take(fmt: str):
        nonlocal pos
        (value,) = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return value

    def read_str() -> str:
        nonlocal pos
        n = take("Q")
        pos += n
        return data[pos - n : pos].decode()

    def read_val(kind: int):
        if kind == 8:
            return read_str()
        if kind == 9:
            elem_kind, n = take("I"), take("Q")
            return [read_val(elem_kind) for _ in range(n)]
        return take(_SCALAR_FMT[kind])

    if take("I") != GGUF_MAGIC or take("I") != 3:
        raise ValueError(f"{path} は GGUF v3 ではありません")

    n_tensors = take("Q")
    n_keys = take("Q")
    meta = {read_str(): read_val(take("I")) for _ in range(n_keys)}
    table = [
        (read_str(), [take("Q") for _ in range(take("I"))][::-1], take("I"), take("Q"))
        for _ in range(n_tensors)
    ]

    align = meta.get("general.alignment", 32)
    base = (pos + align - 1) // align * align
    tensors = {}
    for name, shape, kind, offset in table:
        count = int(np.prod(shape))
        if kind == 0:
            tensors[name] = np.frombuffer(data, "<f4", count, base + offset).reshape(shape)
        elif kind == 8:
            raw = np.frombuffer(data, Q8_0, count // BLOCK, base + offset)
            q = raw["q"].reshape(shape)
            scale = raw["scale"].astype(np.float32).reshape(*shape[:-1], -1)
            tensors[name] = (q, scale)
        else:
            raise ValueError(f"{name}: 未対応の型 {kind}（float32 と Q8_0 のみ対応）")
    return tensors


def dequantize(tensor) -> np.ndarray:
    if not isinstance(tensor, tuple):
        return tensor
    q, scale = tensor
    return (q.reshape(*scale.shape, BLOCK) * scale[..., None]).reshape(q.shape).astype(np.float32)


class QuantizeRewriter:
    def __init__(self, path: Path, tensors: dict, accuracy_level: int):
        self.model = onnx.load(str(path))
        self.graph = self.model.graph
        self.level = accuracy_level
        self.weights = {t.name: numpy_helper.to_array(t) for t in self.graph.initializer}
        self.rank = {v.name: len(v.type.tensor_type.shape.dim) for v in self.graph.value_info}
        self.used: dict[str, bool] = {}
        self.new_inits = []

        # 照合用の int8 重み一覧（QKV 統合重みは Q と KV への分割候補も登録）
        self.known = []
        for name, tensor in tensors.items():
            if not isinstance(tensor, tuple):
                continue
            q, scale = tensor
            self.known.append((name, q, scale))
            if "in_proj" in name:
                n = len(q) // 3
                self.known.append((f"{name}[0:{n}]", q[:n], scale[:n]))
                self.known.append((f"{name}[{n}:{3 * n}]", q[n : 3 * n], scale[n : 3 * n]))

    def _find(self, w: np.ndarray):
        for name, q, scale in self.known:
            if q.shape != w.shape:
                continue
            err = np.abs(dequantize((q, scale)) - w).reshape(*scale.shape, BLOCK).max(-1)
            if (err <= scale * 0.6 + 1e-7).all():
                return name, q, scale
        return None

    def _add_init(self, name: str, array: np.ndarray) -> str:
        self.new_inits.append(numpy_helper.from_array(array, name))
        return name

    def _make_matmul_nbits(self, x: str, matched, out: str, key: str):
        name, q, scale = matched
        self.used[name] = True
        n, k = q.shape
        q_u8 = (q.astype(np.int16) + 128).astype(np.uint8).reshape(n, k // BLOCK, BLOCK)
        b_name = self._add_init(key + "_q8", q_u8)
        s_name = self._add_init(key + "_scale", scale.reshape(-1))
        return helper.make_node(
            "MatMulNBits",
            [x, b_name, s_name],
            [out],
            domain="com.microsoft",
            K=k,
            N=n,
            bits=8,
            block_size=BLOCK,
            accuracy_level=self.level,
        )

    def _fold_const_splits(self) -> list:
        """定数重みに対する Split / Transpose を事前に畳み込む。"""
        nodes = []
        for node in self.graph.node:
            if node.op_type == "Split" and node.input[0] in self.weights:
                sizes = self.weights[node.input[1]]
                parts = np.split(self.weights[node.input[0]], np.cumsum(sizes)[:-1], axis=0)
                for name, part in zip(node.output, parts):
                    self.weights[name] = part
            elif node.op_type == "Transpose" and node.input[0] in self.weights:
                perm = helper.get_attribute_value(node.attribute[0])
                self.weights[node.output[0]] = self.weights[node.input[0]].transpose(perm)
            else:
                nodes.append(node)
        return nodes

    def run(self):
        out_nodes = []
        for node in self._fold_const_splits():
            w = self.weights.get(node.input[1]) if len(node.input) > 1 else None
            out = node.output[0]

            if node.op_type == "MatMul" and w is not None and w.ndim == 2 and (m := self._find(w.T)):
                out_nodes.append(self._make_matmul_nbits(node.input[0], m, out, out))

            elif node.op_type == "Gemm" and w is not None and (m := self._find(w)):
                attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
                assert attrs.get("transB") == 1 and not attrs.get("transA")
                assert attrs.get("alpha", 1) == 1 and attrs.get("beta", 1) == 1
                mm_out = out + "_mm"
                out_nodes.append(self._make_matmul_nbits(node.input[0], m, mm_out, out))
                out_nodes.append(helper.make_node("Add", [mm_out, node.input[2]], [out]))

            elif (
                node.op_type == "Gather"
                and node.input[0] in self.weights
                and self.weights[node.input[0]].ndim == 2
                and (m := self._find(self.weights[node.input[0]]))
            ):
                # 埋め込み表は参照行のみ fp32 に戻す
                name, q, scale = m
                self.used[name] = True
                p = out + "_"
                mk = helper.make_node
                shape = np.array([0] * (self.rank[out] - 1) + [-1], np.int64)
                out_nodes.extend([
                    mk("Gather", [self._add_init(p + "q8", q.reshape(*scale.shape, BLOCK)), node.input[1]], [p + "q"], axis=0),
                    mk("Gather", [self._add_init(p + "scale", scale[..., None]), node.input[1]], [p + "s"], axis=0),
                    mk("Cast", [p + "q"], [p + "f"], to=onnx.TensorProto.FLOAT),
                    mk("Mul", [p + "f", p + "s"], [p + "m"]),
                    mk("Reshape", [p + "m", self._add_init(p + "shape", shape)], [out]),
                ])

            elif node.op_type == "Conv" and w is not None and (m := self._find(w.transpose(0, 2, 1).reshape(len(w), -1))):
                name, q, scale = m
                self.used[name] = True
                value = dequantize((q, scale)).reshape(w.shape[0], w.shape[2], w.shape[1]).transpose(0, 2, 1)
                node.input[1] = self._add_init(out + "_w", np.ascontiguousarray(value))
                out_nodes.append(node)

            elif node.op_type == "Add" and w is not None and w.ndim == 4 and (m := self._find(w.reshape(-1, w.shape[-1]))):
                self.used[m[0]] = True
                node.input[1] = self._add_init(out + "_w", dequantize(m[1:]).reshape(w.shape))
                out_nodes.append(node)

            else:
                out_nodes.append(node)

        needed = {i for n in out_nodes for i in n.input} | {
            i
            for n in out_nodes
            for a in n.attribute
            if a.type == onnx.AttributeProto.GRAPH
            for sub in a.g.node
            for i in sub.input
        }
        existing = {t.name for t in self.graph.initializer}
        kept = [t for t in self.graph.initializer if t.name in needed] + self.new_inits
        kept += [
            numpy_helper.from_array(np.ascontiguousarray(arr), name)
            for name, arr in self.weights.items()
            if name in needed and name not in existing
        ]

        del self.graph.node[:], self.graph.initializer[:], self.graph.value_info[:]
        self.graph.node.extend(out_nodes)
        self.graph.initializer.extend(kept)
        if not any(opset.domain == "com.microsoft" for opset in self.model.opset_import):
            self.model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
        return self.model


def main():
    parser = argparse.ArgumentParser(description="models/ と公式 int8 GGUF から models_int8/ を生成")
    parser.add_argument("--weights", type=Path, required=True, help="tts/・yomi/ の公式重みディレクトリ")
    parser.add_argument("--models", type=Path, default=ROOT / "models", help="入力 fp32 モデルディレクトリ")
    parser.add_argument("--out", type=Path, default=ROOT / "models_int8", help="出力 int8 モデルディレクトリ")
    parser.add_argument("--tts-level", type=int, default=1, choices=(1, 4), help="声モデルの MatMulNBits accuracy_level (1=fp32計算, 4=int8計算)")
    parser.add_argument("--yomi-level", type=int, default=4, choices=(1, 4), help="読みモデルの MatMulNBits accuracy_level (1=fp32計算, 4=int8計算)")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    groups = (
        ("tts", ("tts_encoder", "tts_decoder"), args.tts_level),
        ("yomi", ("yomi_reader", "yomi_accent"), args.yomi_level),
    )
    for kind, names, level in groups:
        gguf_path = args.weights / kind / f"chibi-runtime/chibi-{kind}-int8.gguf"
        tensors = read_gguf(gguf_path)
        used: set[str] = set()
        for name in names:
            src = args.models / f"{name}.onnx"
            dst = args.out / f"{name}.onnx"
            rewriter = QuantizeRewriter(src, tensors, level)
            onnx.save(rewriter.run(), str(dst))
            used |= {u.split("[")[0] for u in rewriter.used}
            print(f"{name}.onnx: int8 行列 {len(rewriter.used)} 個 ({src.stat().st_size / 1e6:.1f} → {dst.stat().st_size / 1e6:.1f} MB)")

        unused = {k for k, t in tensors.items() if isinstance(t, tuple)} - used
        if unused:
            raise SystemExit(f"ONNX に対応付けできなかった int8 重みがあります: {sorted(unused)}")

    for name in ("config.json", "words.tsv"):
        shutil.copyfile(args.models / name, args.out / name)


if __name__ == "__main__":
    main()
