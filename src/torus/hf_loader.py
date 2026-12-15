"""Zero-dependency streaming `.safetensors` loader for HuggingFace checkpoints.

Uses Python's standard library (`json`, `mmap`, `struct`) + NumPy to read single
or sharded (`model.safetensors.index.json`) HuggingFace checkpoints tensor-by-tensor
without loading the full model into host RAM or requiring PyTorch / `safetensors`.
"""

from __future__ import annotations

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    """Convert raw `uint16` bfloat16 bit patterns to contiguous `float32`."""
    u32 = raw_u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def f32_to_bf16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even `float32` -> raw `uint16` bfloat16 bit patterns."""
    f = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f.view(np.uint32)
    # Round to nearest even (skip NaN/Inf overflow handling for finite weights)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype(np.uint16)


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    shard: Path
    data_start: int
    data_end: int


class SafetensorsReader:
    """Memory-mapped single-file or sharded `.safetensors` directory reader."""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        self._files: dict[Path, object] = {}
        self._mmaps: dict[Path, mmap.mmap] = {}
        self.tensors: dict[str, TensorInfo] = {}

        if self.model_dir.is_file():
            shards = [self.model_dir]
        else:
            index_path = self.model_dir / "model.safetensors.index.json"
            single_path = self.model_dir / "model.safetensors"
            if index_path.exists():
                idx = json.loads(index_path.read_text(encoding="utf-8"))
                shard_names = sorted(set(idx["weight_map"].values()))
                shards = [self.model_dir / s for s in shard_names]
            elif single_path.exists():
                shards = [single_path]
            else:
                shards = sorted(self.model_dir.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")

        for shard in shards:
            if not shard.exists():
                raise FileNotFoundError(f"Missing safetensors shard: {shard}")
            fh = open(shard, "rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._files[shard] = fh
            self._mmaps[shard] = mm
            (header_len,) = struct.unpack_from("<Q", mm, 0)
            header = json.loads(mm[8 : 8 + header_len].decode("utf-8"))
            base = 8 + int(header_len)
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                off0, off1 = meta["data_offsets"]
                self.tensors[name] = TensorInfo(
                    name=name,
                    dtype=str(meta["dtype"]),
                    shape=tuple(int(s) for s in meta["shape"]),
                    shard=shard,
                    data_start=base + int(off0),
                    data_end=base + int(off1),
                )

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def keys(self) -> list[str]:
        return list(self.tensors.keys())

    def get_raw_bf16(self, name: str) -> np.ndarray:
        """Return tensor as contiguous `uint16` bfloat16 bit patterns."""
        info = self.tensors[name]
        mm = self._mmaps[info.shard]
        view = memoryview(mm)[info.data_start : info.data_end]
        if info.dtype == "BF16":
            return np.array(np.frombuffer(view, dtype=np.uint16).reshape(info.shape), copy=True)
        if info.dtype == "F32":
            return f32_to_bf16(np.frombuffer(view, dtype=np.float32).reshape(info.shape))
        if info.dtype == "F16":
            return f32_to_bf16(np.frombuffer(view, dtype=np.float16).reshape(info.shape).astype(np.float32))
        raise ValueError(f"Unsupported dtype '{info.dtype}' for BF16 read of '{name}'")

    def get_f32(self, name: str) -> np.ndarray:
        """Return tensor as contiguous `float32`."""
        info = self.tensors[name]
        mm = self._mmaps[info.shard]
        view = memoryview(mm)[info.data_start : info.data_end]
        if info.dtype == "F32":
            return np.array(np.frombuffer(view, dtype=np.float32).reshape(info.shape), copy=True)
        if info.dtype == "BF16":
            return bf16_to_f32(np.frombuffer(view, dtype=np.uint16).reshape(info.shape))
        if info.dtype == "F16":
            return np.frombuffer(view, dtype=np.float16).reshape(info.shape).astype(np.float32, copy=True)
        raise ValueError(f"Unsupported dtype '{info.dtype}' for F32 read of '{name}'")

    def close(self) -> None:
        for mm in self._mmaps.values():
            try:
                mm.close()
            except Exception:
                pass
        for fh in self._files.values():
            try:
                fh.close()  # type: ignore[attr-defined]
            except Exception:
                pass
        self._mmaps.clear()
        self._files.clear()

    def __enter__(self) -> SafetensorsReader:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
