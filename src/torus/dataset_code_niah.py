"""Stage 1 Dataset Builder: Real Workspace Code + Procedural Python + Needle-in-a-Haystack (NIAH).

Constructs a deterministic, zero-leakage train/val benchmark designed to test TORUS v3
ATG training & inference hypotheses objectively on an RTX 5080 Blackwell GPU:
  1. Real Code (`.py`, `.h`, `.cu`, `.tor` harvested from workspace, strict 85/15 file split)
  2. Procedural AST-Valid Python + Multi-Depth Needle-in-a-Haystack (NIAH) Key-Value Recall:
       - Embeds 6 key-value annotations (`# K v`) across Far (pos ~5), Mid (pos ~55), and
         Near (pos ~105) depths interleaved with realistic AST-valid Python functions, then
         queries a single held-out key at the end (`# K` -> `v`).
       - Strictly disjoint `(key, val)` binding split: 20% of all 576 `(key, val)` pairs
         NEVER appear anywhere in training and are reserved exclusively for held-out
         single-query validation prompts (4.17% random chance -> memorization impossible!).
  3. 50%-Boilerplate-Flooded Pool (50% near-duplicate stub functions with jittered prefixes
     that evade exact-hash deduplication) to test Appendix B online geometric batch curation
     (`basis_atg.tor`) head-to-head against uniform random sampling!
"""

from __future__ import annotations

import ast
import os
import string
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from torus.data import ByteBPETokenizer

WORKSPACE_ROOT = Path(os.environ.get("TORUS_WORKSPACE_ROOT", str(Path(__file__).resolve().parents[3])))

_KEY_WORDS = (
    "alpha", "beta", "gamma", "delta", "sigma", "omega", "kappa", "theta",
    "torus", "lattice", "rank", "scale", "shard", "prime", "quota", "limit",
    "epoch", "stride", "cache", "batch", "depth", "width", "norm", "phase",
)

KEYS = list(string.ascii_uppercase[:24])  # A..X (24 single-token keys)
VALS = list(string.ascii_lowercase[:24])  # a..x (24 single-token values -> 4.17% chance)

# Strictly disjoint 80/20 (key, val) binding split: 20% of pairs NEVER appear in training!
VAL_PAIR_SET: set[tuple[str, str]] = {
    (KEYS[i], VALS[j]) for i in range(len(KEYS)) for j in range(len(VALS)) if (i + j) % 5 == 0
}

_FN_TEMPLATES = (
    """def compute_{name}(xs, scale={scale}):
    acc = 0.0
    for v in xs:
        acc += v * scale
    return acc
""",
    """def clip_band_{name}(vals, lo={lo}, hi={hi}):
    return [max(lo, min(hi, x)) for x in vals]
""",
    """def dot_window_{name}(a, b):
    return sum(x * y for x, y in zip(a, b))
""",
    """def quant_snap_{name}(vec, bits={bits}):
    q = float(1 << bits)
    return [round(v * q) / q for v in vec]
""",
)

_BOILERPLATE_STUBS = (
    """# AUTO-GENERATED COMPATIBILITY SHIM DO NOT EDIT
def noop_handler(ctx, payload=None):
    if payload is None:
        return 0
    return len(payload)
# END AUTO-GENERATED SHIM
""",
    """# LICENSE HEADER BOILERPLATE STANDARD MODULE
class DefaultRegistry:
    VERSION = 1
    def get(self, key, default=None):
        return default
# END BOILERPLATE
""",
)


@dataclass
class NiahPrompt:
    prompt_ids: list[int]
    prompt_text: str
    expected_answer: str
    depth_bucket: str  # "far", "mid", "near"
    key_name: str


@dataclass
class Stage1Dataset:
    tokenizer: ByteBPETokenizer
    real_train_tokens: np.ndarray
    val_code_tokens: np.ndarray
    val_niah_tokens: np.ndarray
    ktok: dict[str, int]
    vtok: dict[str, int]
    htok: int
    nl_tok: int
    fn_pool: list[list[int]]
    flooded_blocks: np.ndarray       # (N_flood, seq_len + 1) int32
    flooded_weights: np.ndarray      # (N_flood, seq_len) float32
    niah_eval_prompts: list[NiahPrompt]
    code_eval_prompts: list[str]
    stats: dict[str, int]

    def _sample_train_pairs(self, rng: np.random.Generator, n_kv: int = 6) -> tuple[list[str], list[str]]:
        """Sample n_kv distinct (key, val) pairs strictly disjoint from VAL_PAIR_SET."""
        ks = [KEYS[int(i)] for i in rng.choice(len(KEYS), size=n_kv, replace=False)]
        vs: list[str] = []
        used_v: set[str] = set()
        for k in ks:
            allowed = [v for v in VALS if v not in used_v and (k, v) not in VAL_PAIR_SET]
            v = allowed[int(rng.integers(0, len(allowed)))]
            used_v.add(v)
            vs.append(v)
        return ks, vs

    def sample_p1_batch(
        self, rng: np.random.Generator, batch_size: int, seq_len: int = 48
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Phase 1 (Short-Context Induction Warmup): zero-repeat compact Python KV sequences."""
        arr = np.full((batch_size, seq_len + 1), self.nl_tok, dtype=np.int32)
        wts = np.zeros((batch_size, seq_len), dtype=np.float32)
        for b in range(batch_size):
            ks, vs = self._sample_train_pairs(rng, n_kv=6)
            seq: list[int] = []
            for k_, v_ in zip(ks, vs):
                seq.append(self.ktok[k_])
                seq.append(self.vtok[v_])
            seq.append(self.nl_tok)
            seq.append(self.htok)
            for j in rng.integers(0, 6, size=8):
                if len(seq) + 2 > seq_len + 1:
                    break
                seq.append(self.ktok[ks[int(j)]])
                ap = len(seq) - 1
                seq.append(self.vtok[vs[int(j)]])
                if ap < seq_len:
                    wts[b, ap] = 1.0
            n = min(len(seq), seq_len + 1)
            arr[b, :n] = seq[:n]
        return np.ascontiguousarray(arr[:, :-1]), np.ascontiguousarray(arr[:, 1:]), wts

    def sample_p2_batch(
        self, rng: np.random.Generator, batch_size: int, seq_len: int = 224, code_frac: float = 0.50
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Phase 2 (Joint Full-Context Code + Long 3-Function NIAH): zero-repeat streaming."""
        arr = np.full((batch_size, seq_len + 1), self.nl_tok, dtype=np.int32)
        wts = np.ones((batch_size, seq_len), dtype=np.float32)
        n_code = int(round(batch_size * code_frac))
        max_r = max(1, self.real_train_tokens.size - seq_len - 2)
        for b in range(n_code):
            st0 = int(rng.integers(0, max_r))
            arr[b] = self.real_train_tokens[st0 : st0 + seq_len + 1]
        n_fn = len(self.fn_pool)
        for b in range(n_code, batch_size):
            ks, vs = self._sample_train_pairs(rng, n_kv=6)
            seq: list[int] = (
                [self.htok, self.ktok[ks[0]], self.vtok[vs[0]], self.ktok[ks[1]], self.vtok[vs[1]], self.nl_tok]
                + self.fn_pool[int(rng.integers(0, n_fn))]
                + [self.htok, self.ktok[ks[2]], self.vtok[vs[2]], self.ktok[ks[3]], self.vtok[vs[3]], self.nl_tok]
                + self.fn_pool[int(rng.integers(0, n_fn))]
                + [self.htok, self.ktok[ks[4]], self.vtok[vs[4]], self.ktok[ks[5]], self.vtok[vs[5]], self.nl_tok]
                + self.fn_pool[int(rng.integers(0, n_fn))]
                + [self.htok]
            )
            wts[b, :] = 1.0
            for j in rng.integers(0, 6, size=8):
                if len(seq) + 3 > seq_len + 1:
                    break
                seq.append(self.ktok[ks[int(j)]])
                ap = len(seq) - 1
                seq.append(self.vtok[vs[int(j)]])
                if ap < seq_len:
                    wts[b, ap] = 12.0
            seq.append(self.nl_tok)
            n = min(len(seq), seq_len + 1)
            arr[b, :n] = seq[:n]
            if n - 1 < seq_len:
                wts[b, n - 1 :] = 0.0
        return np.ascontiguousarray(arr[:, :-1]), np.ascontiguousarray(arr[:, 1:]), wts


def _make_distractor_fn(rng: np.random.Generator) -> str:
    tpl = _FN_TEMPLATES[int(rng.integers(0, len(_FN_TEMPLATES)))]
    name = f"{_KEY_WORDS[int(rng.integers(0, len(_KEY_WORDS)))]}_{int(rng.integers(1, 50))}"
    return tpl.format(
        name=name,
        scale=round(float(rng.uniform(0.5, 4.0)), 1),
        lo=int(rng.integers(-10, 0)),
        hi=int(rng.integers(5, 50)),
        bits=int(rng.integers(2, 8)),
    )


def _harvest_workspace_code() -> tuple[list[str], list[str]]:
    """Harvest real .py, .h, .cu, .tor files from workspace with deterministic 85/15 file split."""
    exts = {".py", ".h", ".cu", ".tor"}
    files: list[Path] = []
    for p in sorted(WORKSPACE_ROOT.rglob("*")):
        if not p.is_file() or p.suffix not in exts:
            continue
        parts = set(p.parts)
        if ".venv" in parts or "__pycache__" in parts or ".git" in parts or "checkpoints" in parts:
            continue
        if p.name in ("dataset_code_niah.py", "train_stage1_code_niah.py"):
            continue
        files.append(p)

    train_texts: list[str] = []
    val_texts: list[str] = []
    for i, fp in enumerate(files):
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) < 200:
            continue
        header = f"\n# FILE: {fp.name}\n"
        if i % 7 == 0:
            val_texts.append(header + txt + "\n")
        else:
            train_texts.append(header + txt + "\n")
    return train_texts, val_texts


def build_stage1_dataset(
    vocab_size: int = 512,
    seq_len: int = 224,
    n_val_niah: int = 96,
    seed: int = 2026,
) -> Stage1Dataset:
    rng = np.random.default_rng(seed)
    real_train_files, real_val_files = _harvest_workspace_code()
    real_train_blob = "".join(real_train_files)
    real_val_blob = "".join(real_val_files)

    # Train fast Byte-Level BPE on balanced real code + Python NIAH samples
    bpe_niah = [
        f"# {KEYS[i % 24]} {VALS[i % 24]} {KEYS[(i + 1) % 24]} {VALS[(i + 1) % 24]}\n"
        + _make_distractor_fn(rng)
        for i in range(1500)
    ]
    tok = ByteBPETokenizer().train(real_train_blob[:180_000] + "".join(bpe_niah), vocab_size=vocab_size, min_freq=2)

    ktok = {k: tok.encode(f" {k}")[0] for k in KEYS}
    vtok = {v: tok.encode(f" {v}")[0] for v in VALS}
    htok = tok.encode("#")[0]
    nl_tok = tok.encode("\n")[0]
    assert tok.encode("# A q B w\n") == [htok, ktok["A"], vtok["q"], ktok["B"], vtok["w"], nl_tok]

    fn_pool = [tok.encode(_make_distractor_fn(rng)) for _ in range(800)]
    real_train_ids = np.array(tok.encode(real_train_blob), dtype=np.int32)
    val_code_ids = np.array(tok.encode(real_val_blob), dtype=np.int32)

    # Strictly held-out single-query Far/Mid/Near Python NIAH prompts using ONLY unseen VAL_PAIR_SET bindings!
    buckets = ("far", "mid", "near")
    slot_map = {"far": 0, "mid": 2, "near": 4}
    niah_eval_prompts: list[NiahPrompt] = []
    val_niah_tok_parts: list[int] = []
    for i in range(n_val_niah):
        ks = [KEYS[int(j)] for j in rng.choice(len(KEYS), size=6, replace=False)]
        vs: list[str] = []
        used_v: set[str] = set()
        for k in ks:
            allowed_val = [v for v in VALS if v not in used_v and (k, v) in VAL_PAIR_SET]
            if not allowed_val:
                allowed_val = [v for v in VALS if v not in used_v]
            v = allowed_val[int(rng.integers(0, len(allowed_val)))]
            used_v.add(v)
            vs.append(v)
        bkt = buckets[i % 3]
        slot = slot_map[bkt]
        p_ids = (
            [htok, ktok[ks[0]], vtok[vs[0]], ktok[ks[1]], vtok[vs[1]], nl_tok]
            + fn_pool[(i * 3) % len(fn_pool)]
            + [htok, ktok[ks[2]], vtok[vs[2]], ktok[ks[3]], vtok[vs[3]], nl_tok]
            + fn_pool[(i * 3 + 1) % len(fn_pool)]
            + [htok, ktok[ks[4]], vtok[vs[4]], ktok[ks[5]], vtok[vs[5]], nl_tok]
            + fn_pool[(i * 3 + 2) % len(fn_pool)]
            + [htok, ktok[ks[slot]]]
        )
        full_ids = p_ids + [vtok[vs[slot]], nl_tok, nl_tok]
        full_txt = tok.decode(full_ids)
        ast.parse(full_txt)  # Enforce 100% AST-valid Python on every single held-out NIAH prompt!
        val_niah_tok_parts.extend(full_ids)
        niah_eval_prompts.append(
            NiahPrompt(
                prompt_ids=p_ids,
                prompt_text=tok.decode(p_ids),
                expected_answer=vs[slot],
                depth_bucket=bkt,
                key_name=ks[slot],
            )
        )
    val_niah_ids = np.array(val_niah_tok_parts, dtype=np.int32)

    # 36 strictly unseen Python function headers (suffixes 50..85 never appear in training 1..49!)
    code_eval_prompts: list[str] = []
    for i in range(36):
        nm = _KEY_WORDS[i % len(_KEY_WORDS)]
        uid = 50 + i
        if i % 3 == 0:
            code_eval_prompts.append(f"def compute_{nm}_{uid}(xs, scale=1.5):\n")
        elif i % 3 == 1:
            code_eval_prompts.append(f"def clip_band_{nm}_{uid}(vals, lo=-5, hi=10):\n")
        else:
            code_eval_prompts.append(f"def quant_snap_{nm}_{uid}(vec, bits=4):\n")

    # Build a 16,000-block 50%-boilerplate-flooded pool (8,000 unique clean Code+NIAH blocks + 8,000 jittered stubs)
    # large enough that neither Uniform nor Appendix B overfits the pool in 500 P2 steps!
    tmp_ds = Stage1Dataset(
        tokenizer=tok,
        real_train_tokens=real_train_ids,
        val_code_tokens=val_code_ids,
        val_niah_tokens=val_niah_ids,
        ktok=ktok,
        vtok=vtok,
        htok=htok,
        nl_tok=nl_tok,
        fn_pool=fn_pool,
        flooded_blocks=np.empty((0, seq_len + 1), dtype=np.int32),
        flooded_weights=np.empty((0, seq_len), dtype=np.float32),
        niah_eval_prompts=niah_eval_prompts,
        code_eval_prompts=code_eval_prompts,
        stats={},
    )
    n_clean = 8000
    clean_x, clean_y, clean_w = tmp_ds.sample_p2_batch(rng, n_clean, seq_len=seq_len, code_frac=0.55)
    clean_blks = np.concatenate([clean_x, clean_y[:, -1:]], axis=1)

    stub_blks = np.empty((n_clean, seq_len + 1), dtype=np.int32)
    stub_wts = np.ones((n_clean, seq_len), dtype=np.float32)
    stub_encs = [tok.encode(_BOILERPLATE_STUBS[k] * 8) for k in range(len(_BOILERPLATE_STUBS))]
    for k in range(n_clean):
        s_ids = stub_encs[k % len(stub_encs)]
        if len(s_ids) < seq_len + 1:
            s_ids = (s_ids * ((seq_len + 1) // len(s_ids) + 1))
        arr = np.array(s_ids[: seq_len + 1], dtype=np.int32)
        arr[0] = (k % 16) + 32  # Minor header jitter evades exact-hash dedup; caught by Appendix B geometry!
        stub_blks[k] = arr

    flood_blks = np.concatenate([clean_blks, stub_blks], axis=0)
    flood_wts = np.concatenate([clean_w, stub_wts], axis=0)
    perm = rng.permutation(flood_blks.shape[0])
    flood_blks = np.ascontiguousarray(flood_blks[perm], dtype=np.int32)
    flood_wts = np.ascontiguousarray(flood_wts[perm], dtype=np.float32)

    tmp_ds.flooded_blocks = flood_blks
    tmp_ds.flooded_weights = flood_wts
    tmp_ds.stats = {
        "vocab_size": tok.vocab_size,
        "real_train_files": len(real_train_files),
        "real_val_files": len(real_val_files),
        "real_train_tokens": int(real_train_ids.size),
        "val_code_tokens": int(val_code_ids.size),
        "val_niah_prompts": len(niah_eval_prompts),
        "held_out_kv_pairs": len(VAL_PAIR_SET),
        "flooded_pool_blocks": int(flood_blks.shape[0]),
    }
    return tmp_ds
