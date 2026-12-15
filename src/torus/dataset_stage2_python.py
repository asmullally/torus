"""Stage 2 Dataset Builder: 47 MB Real Production Python Corpus (CPython Stdlib + Libraries + Workspace).

Constructs a strictly zero-leakage, cached large-scale real Python dataset (~12-15M tokens):
  - Harvests all AST-valid `.py` files from CPython stdlib + installed packages + Philosophy workspace.
  - Content-SHA256 deduplicated + deterministic package/module-level 94/6 train/val split
    (so an entire module/package is either strictly train or strictly held-out validation).
  - Trains & disk-caches a fast lossless Byte-Level BPE tokenizer (`vocab_size=2048` or `4096`)
    and pre-tokenized uint16 `.npy` token shards in `atg-lang/checkpoints/stage2_cache/`.
  - Extracts 60 strictly held-out real Python function completion prompts (with realistic
    in-file context preceding `def ...:\n`) for objective `ast.parse()` codegen grading!
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from torus.data import ByteBPETokenizer

WORKSPACE_ROOT = Path(os.environ.get("TORUS_WORKSPACE_ROOT", str(Path(__file__).resolve().parents[3])))
CACHE_DIR = Path(os.environ.get("TORUS_CHECKPOINT_DIR", str(Path(__file__).resolve().parents[2] / "checkpoints"))) / "stage2_cache"


@dataclass
class RealFuncPrompt:
    module_name: str
    func_name: str
    prompt_text: str   # Realistic preceding file context + `def func_name(...):\n`
    header_line: str   # Just the `def ...:` line for clean AST extraction


@dataclass
class Stage2PythonDataset:
    tokenizer: ByteBPETokenizer
    train_tokens: np.ndarray            # 1D int32 array (~10-14M tokens)
    val_tokens: np.ndarray              # 1D int32 array (~700K-1M tokens, strictly unseen modules!)
    func_prompts: list[RealFuncPrompt]  # Real unseen Python function completion prompts
    stats: dict[str, int | float]


def _harvest_python_files() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Harvest clean, AST-valid, content-deduplicated Python files with strict package-level split."""
    py_lib = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    roots = [py_lib, WORKSPACE_ROOT]

    seen_hashes: set[str] = set()
    train_files: list[tuple[str, str]] = []
    val_files: list[tuple[str, str]] = []

    for root in roots:
        if not root.exists():
            continue
        for fp in sorted(root.rglob("*.py")):
            if not fp.is_file():
                continue
            parts = set(fp.parts)
            if any(bad in parts for bad in ("__pycache__", ".venv", ".git", "test", "tests", "checkpoints")):
                continue
            if fp.name in ("dataset_code_niah.py", "train_stage1_code_niah.py",
                           "dataset_stage2_python.py", "train_stage2_code.py"):
                continue
            try:
                sz = fp.stat().st_size
                if sz < 300 or sz > 180_000:
                    continue
                txt = fp.read_text(encoding="utf-8", errors="strict")
            except Exception:
                continue
            # Ensure clean, valid Python (no Python 2 relics or broken templates!)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    ast.parse(txt)
            except SyntaxError:
                continue

            h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            # Group by top-level package / module stem for strict package-level train/val split!
            rel = fp.relative_to(root)
            if rel.parts[0] == "site-packages" and len(rel.parts) >= 2:
                pkg = rel.parts[1]
            else:
                pkg = rel.parts[0]
            pkg_hash = int(hashlib.md5(pkg.encode("utf-8")).hexdigest()[:8], 16)
            mod_label = str(rel)
            if pkg_hash % 16 == 0:
                val_files.append((mod_label, txt))
            else:
                train_files.append((mod_label, txt))

    return train_files, val_files


def _extract_real_func_prompts(val_files: list[tuple[str, str]], max_prompts: int = 60) -> list[RealFuncPrompt]:
    """Extract strictly held-out real top-level Python function headers with in-file context."""
    prompts: list[RealFuncPrompt] = []
    for mod_name, txt in val_files:
        if len(prompts) >= max_prompts:
            break
        try:
            tree = ast.parse(txt)
        except SyntaxError:
            continue
        lines = txt.splitlines()
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            if node.decorator_list or len(node.body) < 2:
                continue
            # Require a single-line `def ...:` header so completion starts cleanly on the body!
            start_idx = node.lineno - 1
            if start_idx < 2 or start_idx >= len(lines):
                continue
            header = lines[start_idx]
            if not header.startswith("def ") or not header.rstrip().endswith(":"):
                continue
            # Take up to 18 preceding lines of authentic module context + the function header!
            ctx_start = max(0, start_idx - 18)
            ctx_lines = lines[ctx_start : start_idx + 1]
            prompt_text = "\n".join(ctx_lines) + "\n"
            if len(prompt_text) < 60 or len(prompt_text) > 1200:
                continue
            prompts.append(
                RealFuncPrompt(
                    module_name=mod_name,
                    func_name=node.name,
                    prompt_text=prompt_text,
                    header_line=header,
                )
            )
            if len(prompts) >= max_prompts:
                break
    return prompts


def build_stage2_python_dataset(
    vocab_size: int = 2048,
    max_bpe_sample_bytes: int = 1_500_000,
    force_rebuild: bool = False,
) -> Stage2PythonDataset:
    """Build or load the cached 47 MB Stage 2 real Python dataset & ByteBPETokenizer."""
    if vocab_size > 65535:
        raise ValueError(f"uint16 shard encoding requires vocab_size <= 65535, got {vocab_size}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = CACHE_DIR / f"bpe_{vocab_size}.json"
    tr_path = CACHE_DIR / f"train_tokens_v{vocab_size}.npy"
    va_path = CACHE_DIR / f"val_tokens_v{vocab_size}.npy"
    meta_path = CACHE_DIR / f"meta_v{vocab_size}.json"

    if (
        not force_rebuild
        and tok_path.exists()
        and tr_path.exists()
        and va_path.exists()
        and meta_path.exists()
    ):
        tok = ByteBPETokenizer.load(tok_path)
        tr_ids = np.load(tr_path).astype(np.int32, copy=False)
        va_ids = np.load(va_path).astype(np.int32, copy=False)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        prompts = [RealFuncPrompt(**p) for p in meta["func_prompts"]]
        return Stage2PythonDataset(
            tokenizer=tok,
            train_tokens=tr_ids,
            val_tokens=va_ids,
            func_prompts=prompts,
            stats=meta["stats"],
        )

    t0 = time.perf_counter()
    train_files, val_files = _harvest_python_files()
    raw_train_mb = sum(len(t.encode("utf-8")) for _, t in train_files) / 1e6
    raw_val_mb = sum(len(t.encode("utf-8")) for _, t in val_files) / 1e6
    prompts = _extract_real_func_prompts(val_files, max_prompts=60)

    # Sample evenly across train files for balanced BPE vocabulary training!
    stride = max(1, len(train_files) // 180)
    bpe_chunks: list[str] = []
    bpe_bytes = 0
    for _, txt in train_files[::stride]:
        take = txt[:12_000]
        bpe_chunks.append(take)
        bpe_bytes += len(take)
        if bpe_bytes >= max_bpe_sample_bytes:
            break
    tok = ByteBPETokenizer().train("".join(bpe_chunks), vocab_size=vocab_size, min_freq=3)

    # Encode all train & val Python files with clean module headers
    rng = np.random.default_rng(2026)
    tr_order = rng.permutation(len(train_files))
    tr_parts: list[np.ndarray] = []
    for idx in tr_order:
        name, txt = train_files[int(idx)]
        ids = tok.encode(f"\n# MODULE: {name}\n" + txt + "\n")
        tr_parts.append(np.array(ids, dtype=np.uint16))
    tr_u16 = np.concatenate(tr_parts)

    va_parts: list[np.ndarray] = []
    for name, txt in val_files:
        ids = tok.encode(f"\n# MODULE: {name}\n" + txt + "\n")
        va_parts.append(np.array(ids, dtype=np.uint16))
    va_u16 = np.concatenate(va_parts)

    stats: dict[str, int | float] = {
        "vocab_size": tok.vocab_size,
        "train_files": len(train_files),
        "val_files": len(val_files),
        "raw_train_mb": round(raw_train_mb, 2),
        "raw_val_mb": round(raw_val_mb, 2),
        "train_tokens": int(tr_u16.size),
        "val_tokens": int(va_u16.size),
        "bytes_per_token": round((raw_train_mb * 1e6) / max(1, tr_u16.size), 2),
        "func_prompts": len(prompts),
        "build_sec": round(time.perf_counter() - t0, 2),
    }

    tok.save(tok_path)
    np.save(tr_path, tr_u16)
    np.save(va_path, va_u16)
    meta_path.write_text(
        json.dumps({"stats": stats, "func_prompts": [p.__dict__ for p in prompts]}, indent=2),
        encoding="utf-8",
    )

    return Stage2PythonDataset(
        tokenizer=tok,
        train_tokens=tr_u16.astype(np.int32),
        val_tokens=va_u16.astype(np.int32),
        func_prompts=prompts,
        stats=stats,
    )


if __name__ == "__main__":
    ds = build_stage2_python_dataset(vocab_size=2048)
    print("Stage 2 Real Python Dataset built/loaded:", ds.stats)
    print("Sample held-out function prompt:", ds.func_prompts[0].module_name, "->", ds.func_prompts[0].func_name)
