"""Stage 4 Dataset Builder: ~158 MB Balanced Multi-Language Code + Technical English Corpus.

Assembles a strictly zero-leakage, content-SHA256-deduplicated, 5-bucket corpus (~45-55M unique
tokens, `vocab_size=4096`) entirely from local system sources (zero network required):
  1. Python (~38 MB):         AST-valid CPython 3.14 stdlib + libraries + /usr/share + workspace
  2. C / C++ / CUDA / TORUS (~40 MB): Clean .c/.cpp/.cc/.cu/.tor/.hpp + curated multi-library /usr/include .h
  3. JS/TS/QML/Shell/Lua/Perl (~28 MB): Clean non-minified scripts & frameworks
  4. Technical Docs (~20 MB): Clean README/Markdown/RST technical documentation (no license spam)
  5. Linux/POSIX Manpages (~32 MB): Clean troff-stripped English manuals from man1/2/3/5/7

Maintains strict top-level package/module-level 94/6 train/val splits and outputs:
  - Interleaved shuffled `train_tokens_v4096.npy` (~45-55M unique uint16 tokens)
  - Four separate strictly held-out per-domain val shards (`python`, `c_cpp`, `web_sys`, `docs_man`)
  - 60 strictly held-out real Python stdlib function completion prompts (`RealFuncPrompt`)
  - Cached 4096-vocab lossless Byte-Level BPE tokenizer (`atg-lang/checkpoints/stage4_cache/`).
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
import os
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from torus.data import ByteBPETokenizer
from torus.dataset_stage2_python import RealFuncPrompt, _extract_real_func_prompts

WORKSPACE_ROOT = Path(os.environ.get("TORUS_WORKSPACE_ROOT", str(Path(__file__).resolve().parents[3])))
CACHE_DIR = Path(os.environ.get("TORUS_CHECKPOINT_DIR", str(Path(__file__).resolve().parents[2] / "checkpoints"))) / "stage4_cache"

_TROFF_ESC_RE = re.compile(r"\\f[A-Z0-9]|\\f\([^)]+\)|\\\(..|\\&|\\-|\\%")
_TROFF_WS_RE = re.compile(r"\n{3,}")


@dataclass
class Stage4MultiLangDataset:
    tokenizer: ByteBPETokenizer
    train_tokens: np.ndarray
    val_tokens_by_domain: dict[str, np.ndarray]  # python, c_cpp, web_sys, docs_man
    func_prompts: list[RealFuncPrompt]
    stats: dict[str, object]


def _is_val_pkg(pkg_key: str) -> bool:
    h = int(hashlib.md5(pkg_key.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 16) == 0


def _looks_clean_code(txt: str, max_avg_line: float = 115.0, max_line: int = 600) -> bool:
    lines = txt.splitlines()
    if len(lines) < 6:
        return False
    lens = [len(l) for l in lines]
    if max(lens) > max_line:
        return False
    if (sum(lens) / len(lens)) > max_avg_line:
        return False
    return True


def _looks_clean_c_header(txt: str) -> bool:
    if not _looks_clean_code(txt, max_avg_line=110.0, max_line=450):
        return False
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    if len(lines) < 12:
        return False
    # Reject giant macro-only or hex-lookup-table headers
    n_def = sum(1 for l in lines if l.startswith("#define "))
    n_hex = sum(1 for l in lines if l.count("0x") >= 4)
    if n_def > 0.55 * len(lines) or n_hex > 0.25 * len(lines):
        return False
    return True


def _strip_troff_manpage(raw: str) -> str:
    """Convert raw troff/groff manpage source into crisp, readable technical English + code."""
    out: list[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith('.\\"') or s.startswith("'\\\""):
            continue
        if s.startswith("."):
            parts = s.split(None, 1)
            cmd = parts[0]
            arg = parts[1].strip().strip('"') if len(parts) > 1 else ""
            if cmd == ".SH":
                out.append(f"\n## {arg}")
            elif cmd == ".SS":
                out.append(f"\n### {arg}")
            elif cmd in (".B", ".I", ".BI", ".BR", ".IB", ".IR", ".RB", ".RI", ".SM"):
                if arg:
                    out.append(arg.replace('"', ""))
            elif cmd in (".PP", ".LP", ".P", ".TP", ".IP", ".br"):
                out.append("")
            elif cmd == ".TH" and arg:
                out.append(f"# {arg}")
            continue
        out.append(line)
    txt = "\n".join(out)
    txt = _TROFF_ESC_RE.sub(lambda m: "-" if m.group(0) == "\\-" else "", txt)
    txt = _TROFF_WS_RE.sub("\n\n", txt).strip()
    return txt


def _harvest_all_domains() -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[tuple[str, str]]]]:
    seen_hashes: set[str] = set()
    train_buckets: dict[str, list[tuple[str, str]]] = {
        "python": [], "c_cpp": [], "web_sys": [], "docs": [], "man": [],
    }
    val_buckets: dict[str, list[tuple[str, str]]] = {
        "python": [], "c_cpp": [], "web_sys": [], "docs": [], "man": [],
    }
    byte_caps = {
        "python": 40_000_000,
        "c_cpp":  42_000_000,
        "web_sys": 28_000_000,
        "docs":   22_000_000,
        "man":    32_000_000,
    }
    byte_used = {k: 0 for k in byte_caps}

    def _add(bucket: str, pkg_key: str, label: str, header_prefix: str, txt: str, header_suffix: str = "") -> bool:
        if byte_used[bucket] >= byte_caps[bucket]:
            return False
        raw_b = txt.encode("utf-8")
        h = hashlib.sha256(raw_b).hexdigest()
        if h in seen_hashes:
            return False
        seen_hashes.add(h)
        formatted = f"{header_prefix}{label}{header_suffix}\n{txt}\n"
        if _is_val_pkg(pkg_key):
            val_buckets[bucket].append((label, txt if bucket == "python" else formatted))
        else:
            train_buckets[bucket].append((label, formatted))
            byte_used[bucket] += len(raw_b)
        return True

    # ---- 1. PYTHON (~38 MB) ----
    py_lib = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    for root in (py_lib, Path("/usr/share"), WORKSPACE_ROOT):
        if not root.exists():
            continue
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted(d for d in dns if d not in ("__pycache__", ".venv", ".git", "test", "tests", "checkpoints", "locale", "icons", "themes"))
            for fn in sorted(fns):
                if not fn.endswith(".py"):
                    continue
                if fn in ("dataset_code_niah.py", "train_stage1_code_niah.py", "dataset_stage2_python.py",
                          "train_stage2_code.py", "dataset_stage4_multilang.py", "train_stage3_flagship.py", "train_stage4_120m.py"):
                    continue
                fp = Path(dp) / fn
                try:
                    sz = fp.stat().st_size
                    if sz < 300 or sz > 180_000:
                        continue
                    txt = fp.read_text(encoding="utf-8", errors="strict")
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", SyntaxWarning)
                        ast.parse(txt)
                except Exception:
                    continue
                rel = fp.relative_to(root)
                pkg = rel.parts[1] if (rel.parts[0] == "site-packages" and len(rel.parts) >= 2) else rel.parts[0]
                _add("python", pkg, str(rel), "\n# LANG: python | FILE: ", txt)

    # ---- 2. C / C++ / CUDA / TORUS (~42 MB) ----
    # First take ALL implementation files (.c, .cpp, .cc, .cu, .tor, .hpp)
    impl_roots = [WORKSPACE_ROOT, Path("/usr/share"), Path("/usr/lib/gcc"), Path("/usr/lib/clang"), Path("/usr/include")]
    for root in impl_roots:
        if not root.exists():
            continue
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted(d for d in dns if d not in (".git", ".venv", "__pycache__", "checkpoints", "locale", "icons"))
            for fn in sorted(fns):
                ext = Path(fn).suffix.lower()
                if ext not in (".c", ".cpp", ".cc", ".cu", ".tor", ".hpp"):
                    continue
                fp = Path(dp) / fn
                try:
                    sz = fp.stat().st_size
                    if sz < 300 or sz > 160_000:
                        continue
                    txt = fp.read_text(encoding="utf-8", errors="strict")
                except Exception:
                    continue
                if not _looks_clean_code(txt):
                    continue
                rel = fp.relative_to(root)
                pkg = "c_pkg_" + rel.parts[0]
                _add("c_cpp", pkg, str(rel), "\n/* LANG: c_cpp | FILE: ", txt, " */")

    # Next add curated multi-library .h headers from /usr/include (evenly strided across libraries!)
    inc_root = Path("/usr/include")
    if inc_root.exists() and byte_used["c_cpp"] < byte_caps["c_cpp"]:
        h_files: list[Path] = []
        for dp, dns, fns in os.walk(inc_root):
            dns.sort()
            for fn in sorted(fns):
                if fn.endswith(".h"):
                    h_files.append(Path(dp) / fn)
        # Deterministic interleaved stride so we sample evenly across ALL libraries (c++, linux, llvm, qt6, openssl, GL, etc.)!
        rng_h = np.random.default_rng(1042)
        order_h = rng_h.permutation(len(h_files))
        for idx in order_h:
            if byte_used["c_cpp"] >= byte_caps["c_cpp"]:
                break
            fp = h_files[int(idx)]
            try:
                sz = fp.stat().st_size
                if sz < 500 or sz > 90_000:
                    continue
                txt = fp.read_text(encoding="utf-8", errors="strict")
            except Exception:
                continue
            if not _looks_clean_c_header(txt):
                continue
            rel = fp.relative_to(inc_root)
            pkg = "inc_" + rel.parts[0]
            _add("c_cpp", pkg, str(rel), "\n/* LANG: c_cpp | HEADER: ", txt, " */")

    # ---- 3. JS / TS / QML / SHELL / LUA / PERL (~28 MB) ----
    web_exts = {".js", ".ts", ".qml", ".sh", ".lua", ".pl", ".pm"}
    for root in (Path("/usr/lib/node_modules"), Path("/usr/share/perl5"), Path("/usr/share/lua"), Path("/usr/share"), WORKSPACE_ROOT):
        if not root.exists():
            continue
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted(d for d in dns if d not in (".git", "__pycache__", "checkpoints", "locale", "icons", "themes", "terminfo", "test", "tests"))
            for fn in sorted(fns):
                ext = Path(fn).suffix.lower()
                if ext not in web_exts:
                    continue
                if byte_used["web_sys"] >= byte_caps["web_sys"]:
                    break
                fp = Path(dp) / fn
                try:
                    sz = fp.stat().st_size
                    if sz < 300 or sz > 120_000:
                        continue
                    txt = fp.read_text(encoding="utf-8", errors="strict")
                except Exception:
                    continue
                if not _looks_clean_code(txt, max_avg_line=105.0, max_line=420):
                    continue
                rel = fp.relative_to(root)
                sub_pkg = rel.parts[1] if len(rel.parts) >= 2 else rel.parts[0]
                pkg = f"ws_{ext}_{sub_pkg}"
                _add("web_sys", pkg, str(rel), f"\n// LANG: {ext.lstrip('.')} | FILE: ", txt)

    # ---- 4. TECHNICAL MARKDOWN / RST / DOCS (~22 MB) ----
    doc_exts = {".md", ".rst", ".txt"}
    bad_doc_names = {"LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING", "AUTHORS", "CHANGELOG", "ChangeLog", "NEWS", "THANKS"}
    for root in (Path("/usr/share/doc"), Path("/usr/share"), WORKSPACE_ROOT):
        if not root.exists():
            continue
        for dp, dns, fns in os.walk(root):
            dns[:] = sorted(d for d in dns if d not in (".git", "__pycache__", "checkpoints", "locale", "icons", "themes", "terminfo", "man"))
            for fn in sorted(fns):
                ext = Path(fn).suffix.lower()
                if ext not in doc_exts or fn in bad_doc_names or "license" in fn.lower() or "changelog" in fn.lower():
                    continue
                if byte_used["docs"] >= byte_caps["docs"]:
                    break
                fp = Path(dp) / fn
                try:
                    sz = fp.stat().st_size
                    if sz < 400 or sz > 140_000:
                        continue
                    txt = fp.read_text(encoding="utf-8", errors="strict")
                except Exception:
                    continue
                if not _looks_clean_code(txt, max_avg_line=140.0, max_line=800):
                    continue
                rel = fp.relative_to(root)
                pkg = "doc_" + rel.parts[0]
                _add("docs", pkg, str(rel), "\n# LANG: docs | FILE: ", txt)

    # ---- 5. LINUX / POSIX / C TECHNICAL ENGLISH MANPAGES (~32 MB) ----
    man_files: list[Path] = []
    for sec in ("man1", "man2", "man3", "man5", "man7"):
        p = Path("/usr/share/man") / sec
        if p.exists():
            man_files.extend(sorted(p.glob("*.gz")))
    rng_m = np.random.default_rng(2042)
    for idx in rng_m.permutation(len(man_files)):
        if byte_used["man"] >= byte_caps["man"]:
            break
        fp = man_files[int(idx)]
        try:
            if fp.stat().st_size < 400 or fp.stat().st_size > 45_000:
                continue
            with gzip.open(fp, "rt", encoding="utf-8", errors="ignore") as f:
                raw = f.read()
            if raw.startswith(".so "):
                continue
            txt = _strip_troff_manpage(raw)
        except Exception:
            continue
        if len(txt) < 500 or len(txt) > 80_000:
            continue
        label = f"{fp.parent.name}/{fp.stem}"
        pkg = "man_" + fp.stem.split(".")[0].split("_")[0]
        _add("man", pkg, label, "\n# LANG: man | PAGE: ", txt)

    return train_buckets, val_buckets


def build_stage4_multilang_dataset(
    vocab_size: int = 4096,
    force_rebuild: bool = False,
) -> Stage4MultiLangDataset:
    if vocab_size > 65535:
        raise ValueError(f"uint16 shard encoding requires vocab_size <= 65535, got {vocab_size}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = CACHE_DIR / f"bpe_{vocab_size}.json"
    tr_path = CACHE_DIR / f"train_tokens_v{vocab_size}.npy"
    meta_path = CACHE_DIR / f"meta_v{vocab_size}.json"
    val_domains = ("python", "c_cpp", "web_sys", "docs_man")
    val_paths = {d: CACHE_DIR / f"val_{d}_v{vocab_size}.npy" for d in val_domains}

    if (
        not force_rebuild
        and tok_path.exists()
        and tr_path.exists()
        and meta_path.exists()
        and all(p.exists() for p in val_paths.values())
    ):
        tok = ByteBPETokenizer.load(tok_path)
        tr_ids = np.load(tr_path).astype(np.int32, copy=False)
        val_map = {d: np.load(p).astype(np.int32, copy=False) for d, p in val_paths.items()}
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        prompts = [RealFuncPrompt(**p) for p in meta["func_prompts"]]
        return Stage4MultiLangDataset(
            tokenizer=tok, train_tokens=tr_ids, val_tokens_by_domain=val_map,
            func_prompts=prompts, stats=meta["stats"],
        )

    t0 = time.perf_counter()
    print("[Stage 4 Dataset] Harvesting 5-domain local multi-language code + docs corpus...", flush=True)
    train_buckets, val_buckets = _harvest_all_domains()
    for k in train_buckets:
        tr_mb = sum(len(t.encode("utf-8")) for _, t in train_buckets[k]) / 1e6
        va_mb = sum(len(t.encode("utf-8")) for _, t in val_buckets[k]) / 1e6
        print(f"  bucket {k:<8s} | train={len(train_buckets[k]):5d} files ({tr_mb:5.2f} MB) | val={len(val_buckets[k]):4d} files ({va_mb:4.2f} MB)", flush=True)

    # Extract 60 strictly held-out real Python function prompts (same standard as Stage 2/3!)
    prompts = _extract_real_func_prompts(val_buckets["python"], max_prompts=60)

    # Sample balanced 2.0 MB across all 5 buckets for 4096-vocab Byte-Level BPE training!
    bpe_chunks: list[str] = []
    for k, items in train_buckets.items():
        if not items:
            continue
        stride = max(1, len(items) // 70)
        got = 0
        for _, txt in items[::stride]:
            take = txt[:8000]
            bpe_chunks.append(take)
            got += len(take)
            if got >= 400_000:
                break
    tb0 = time.perf_counter()
    print(f"[Stage 4 Dataset] Training {vocab_size}-vocab ByteBPETokenizer on {sum(len(c) for c in bpe_chunks)/1e6:.2f} MB balanced sample...", flush=True)
    tok = ByteBPETokenizer().train("".join(bpe_chunks), vocab_size=vocab_size, min_freq=3)
    print(f"[Stage 4 Dataset] BPE trained in {time.perf_counter() - tb0:.1f}s (vocab={tok.vocab_size})", flush=True)

    # Interleave & shuffle all 5 train buckets into one rich training token stream!
    all_train_docs: list[str] = []
    for items in train_buckets.values():
        all_train_docs.extend(txt for _, txt in items)
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(all_train_docs))

    te0 = time.perf_counter()
    tr_parts: list[np.ndarray] = []
    for idx in perm:
        ids = tok.encode(all_train_docs[int(idx)])
        tr_parts.append(np.array(ids, dtype=np.uint16))
    tr_u16 = np.concatenate(tr_parts)
    print(f"[Stage 4 Dataset] Encoded {len(all_train_docs)} train docs -> {tr_u16.size/1e6:.2f}M tokens in {time.perf_counter() - te0:.1f}s", flush=True)

    # Encode 4 separate strictly held-out per-domain validation shards!
    val_grouped: dict[str, list[str]] = {
        "python": [f"\n# LANG: python | FILE: {nm}\n{txt}\n" for nm, txt in val_buckets["python"]],
        "c_cpp": [txt for _, txt in val_buckets["c_cpp"]],
        "web_sys": [txt for _, txt in val_buckets["web_sys"]],
        "docs_man": [txt for _, txt in val_buckets["docs"]] + [txt for _, txt in val_buckets["man"]],
    }
    val_u16: dict[str, np.ndarray] = {}
    for d, docs in val_grouped.items():
        parts = [np.array(tok.encode(t), dtype=np.uint16) for t in docs]
        val_u16[d] = np.concatenate(parts) if parts else np.zeros((2048,), dtype=np.uint16)

    raw_train_mb = sum(len(t.encode("utf-8")) for t in all_train_docs) / 1e6
    stats: dict[str, object] = {
        "vocab_size": tok.vocab_size,
        "train_docs": len(all_train_docs),
        "raw_train_mb": round(raw_train_mb, 2),
        "train_tokens": int(tr_u16.size),
        "bytes_per_token": round((raw_train_mb * 1e6) / max(1, tr_u16.size), 2),
        "bucket_mb": {k: round(sum(len(t.encode("utf-8")) for _, t in v) / 1e6, 2) for k, v in train_buckets.items()},
        "val_tokens": {d: int(a.size) for d, a in val_u16.items()},
        "func_prompts": len(prompts),
        "build_sec": round(time.perf_counter() - t0, 2),
    }

    tok.save(tok_path)
    np.save(tr_path, tr_u16)
    for d, arr in val_u16.items():
        np.save(val_paths[d], arr)
    meta_path.write_text(
        json.dumps({"stats": stats, "func_prompts": [p.__dict__ for p in prompts]}, indent=2),
        encoding="utf-8",
    )

    return Stage4MultiLangDataset(
        tokenizer=tok,
        train_tokens=tr_u16.astype(np.int32),
        val_tokens_by_domain={d: a.astype(np.int32) for d, a in val_u16.items()},
        func_prompts=prompts,
        stats=stats,
    )


if __name__ == "__main__":
    ds = build_stage4_multilang_dataset(vocab_size=4096)
    print("Stage 4 Multi-Language Dataset ready:", json.dumps(ds.stats, indent=2))
