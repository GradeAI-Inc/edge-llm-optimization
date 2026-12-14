"""Fast GGUF header inspection for validating speculative drafters before launch."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Set


_GGUF_MAGIC = 0x46554747  # 'GGUF' little-endian


@dataclass(frozen=True)
class GgufDraftInfo:
    """Metadata and tensor summary read directly from a local GGUF file header."""

    arch: Optional[str]
    kv: Dict[str, object]
    tensor_names: Set[str]

    @property
    def has_markov(self) -> bool:
        return "markov_w1.weight" in self.tensor_names

    @property
    def has_confidence_head(self) -> bool:
        return "conf_proj.weight" in self.tensor_names or self.kv.get("dflash.has_confidence_head") == 1

    @property
    def has_dflash2_selector(self) -> bool:
        return "selector_hidden.weight" in self.tensor_names

    @property
    def has_mrope_sections(self) -> bool:
        for key, val in self.kv.items():
            if key.endswith("rope.dimension_sections") and isinstance(val, list):
                return any(bool(x) for x in val)
        return False

    def effective_spec_type(self, requested: str) -> str:
        """Pick the llama-server --spec-type compatible with this draft GGUF."""
        if self.arch == "dflash":
            if self.has_markov:
                return "draft-dspark"
            if self.has_dflash2_selector:
                return "draft-dflash2"
            return "draft-dflash"
        return requested


def _skip_or_read_val(fh, vtype: int, keep_array: bool = False):
    if vtype == 8:  # string
        n = struct.unpack("<Q", fh.read(8))[0]
        raw = fh.read(n)
        return raw.decode("utf-8", "replace")
    if vtype in (0, 1, 7):
        b = fh.read(1)
        return struct.unpack("<b" if vtype == 1 else "<B", b)[0]
    if vtype in (2, 3):
        return struct.unpack("<h" if vtype == 2 else "<H", fh.read(2))[0]
    if vtype in (4, 5, 6):
        fmt = "<i" if vtype == 4 else ("<I" if vtype == 5 else "<f")
        return struct.unpack(fmt, fh.read(4))[0]
    if vtype in (10, 11, 12):
        fmt = "<q" if vtype == 10 else ("<Q" if vtype == 11 else "<d")
        return struct.unpack(fmt, fh.read(8))[0]
    if vtype == 9:  # array
        et, ln = struct.unpack("<IQ", fh.read(12))
        scalar_sizes = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}
        if et in scalar_sizes and (not keep_array or ln > 64):
            fh.seek(ln * scalar_sizes[et], 1)
            return f"<array[{ln}]>"
        if et == 8 and ln > 64:
            for _ in range(ln):
                slen = struct.unpack("<Q", fh.read(8))[0]
                fh.seek(slen, 1)
            return f"<str_array[{ln}]>"
        return [_skip_or_read_val(fh, et, keep_array=keep_array) for _ in range(ln)]
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def inspect_gguf(path: str | Path) -> GgufDraftInfo:
    """Read GGUF KV metadata and tensor names without loading tensor data."""
    p = Path(path)
    with p.open("rb") as fh:
        magic, _version, tensor_count, kv_count = struct.unpack("<IIQQ", fh.read(24))
        if magic != _GGUF_MAGIC:
            raise ValueError(f"{p} is not a valid GGUF file")
        kv: Dict[str, object] = {}
        for _ in range(kv_count):
            klen = struct.unpack("<Q", fh.read(8))[0]
            key = fh.read(klen).decode("utf-8", "replace")
            vtype = struct.unpack("<I", fh.read(4))[0]
            keep = any(
                tok in key
                for tok in (
                    "architecture",
                    "dflash",
                    "rope.dimension_sections",
                    "vocab_size",
                    "block_size",
                )
            )
            val = _skip_or_read_val(fh, vtype, keep_array=keep)
            if keep:
                kv[key] = val
        tensor_names: Set[str] = set()
        for _ in range(tensor_count):
            tlen = struct.unpack("<Q", fh.read(8))[0]
            tname = fh.read(tlen).decode("utf-8", "replace")
            ndim = struct.unpack("<I", fh.read(4))[0]
            fh.seek(8 * ndim + 4 + 8, 1)
            tensor_names.add(tname)
    arch = kv.get("general.architecture")
    return GgufDraftInfo(
        arch=str(arch) if arch is not None else None,
        kv=kv,
        tensor_names=tensor_names,
    )
