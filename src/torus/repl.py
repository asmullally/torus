#!/usr/bin/env python3
"""TORUS v3 Interactive Local REPL & Code-Completion CLI (Blackwell Packed-INT4 + CSR 2^q K).

Zero-PyTorch, zero-CUDA-SDK native GPU code/text completion engine running directly
on your RTX 5080 (`sm_120`) with:
  - True hardware-packed INT4 (`uint8` nibbles) + fused CSR `2^q K` sparse outlier GEMV
  - 8-warp Split-KV Flash-Decoding (`~784 tok/s` from `23.7 MB` VRAM on 43M, or `~66 MB` on 120M!)
  - Real-time token streaming, live `tok/s` & VRAM telemetry, stateful multi-turn KV-cache
  - Live in-place `TwoErrorKVCache` compression (`/kv compress 48`), `/mode fp32|packed_int4`,
    `/ast` Python syntax validator, `/bench` side-by-side speedup test, and one-shot CLI mode!

Examples:
  # Interactive REPL (auto-picks 120M multi-lang if trained, else 43M Python):
  PYTHONPATH=atg-lang/src python3 atg-lang/torus_repl.py

  # Explicit model selection:
  PYTHONPATH=atg-lang/src python3 atg-lang/torus_repl.py --model 43m
  PYTHONPATH=atg-lang/src python3 atg-lang/torus_repl.py --model 120m

  # One-shot CLI completion (for editors, pipes, or scripts):
  PYTHONPATH=atg-lang/src python3 atg-lang/torus_repl.py --model 43m --prompt "def flatten_dict(d, prefix=''):" --check-ast
  PYTHONPATH=atg-lang/src python3 atg-lang/torus_repl.py --file snippet.py --max-tokens 120 --temp 0.2 --rep 1.18
"""

from __future__ import annotations

import argparse
import ast
import codecs
import gc
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from torus.data import ByteBPETokenizer
from torus.gpu import get_gpu
from torus.infer import TorusInferenceEngine
from torus.nn import TorusTransformerLM, load_checkpoint

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CKPT = _REPO_ROOT / "checkpoints" if (_REPO_ROOT / "checkpoints").exists() else (Path.cwd() / "checkpoints")
CKPT_DIR = Path(os.environ.get("TORUS_CHECKPOINT_DIR", str(_DEFAULT_CKPT)))


def _find_tok(subpath: str, flat_name: str) -> Path:
    p1 = CKPT_DIR / subpath
    if p1.exists():
        return p1
    p2 = CKPT_DIR.parent / "tokenizers" / flat_name
    if p2.exists():
        return p2
    return p1


@dataclass
class ModelPreset:
    name: str
    desc: str
    ckpt_path: Path
    tok_path: Path
    vocab_size: int
    dim: int
    n_layers: int
    n_heads: int
    hidden_dim: int
    max_seq_len: int
    deadzone: float = 0.65
    qk_norm: bool = True


PRESETS: dict[str, ModelPreset] = {
    "120m": ModelPreset(
        name="120m",
        desc="119.6M 12L Multi-Language Code+Docs (Python/C++/JS/Shell/Manpages)",
        ckpt_path=CKPT_DIR / "stage4_torus_120m_int4_multilang.npz",
        tok_path=_find_tok("stage4_cache/bpe_4096.json", "bpe_4096.json"),
        vocab_size=4096,
        dim=768,
        n_layers=12,
        n_heads=12,
        hidden_dim=3072,
        max_seq_len=1024,
        deadzone=0.65,
        qk_norm=True,
    ),
    "43m": ModelPreset(
        name="43m",
        desc="43.0M 12L T=1024 TORUS-Code Python Flagship (Stage 3)",
        ckpt_path=CKPT_DIR / "stage3_torus_43m_t1024_int4_python.npz",
        tok_path=_find_tok("stage2_cache/bpe_2048.json", "bpe_2048.json"),
        vocab_size=2048,
        dim=512,
        n_layers=12,
        n_heads=8,
        hidden_dim=1536,
        max_seq_len=1024,
        deadzone=0.65,
        qk_norm=True,
    ),
    "43m-s2": ModelPreset(
        name="43m-s2",
        desc="43.0M 12L Stage 2 Python Checkpoint",
        ckpt_path=CKPT_DIR / "stage2_torus_43m_int4_python.npz",
        tok_path=_find_tok("stage2_cache/bpe_2048.json", "bpe_2048.json"),
        vocab_size=2048,
        dim=512,
        n_layers=12,
        n_heads=8,
        hidden_dim=1536,
        max_seq_len=1024,
        deadzone=0.65,
        qk_norm=True,
    ),
}


def resolve_preset(model_arg: str) -> ModelPreset:
    if model_arg == "auto":
        for key in ("120m", "43m", "43m-s2"):
            p = PRESETS[key]
            if p.ckpt_path.exists() and p.tok_path.exists():
                return p
        raise FileNotFoundError(f"No trained TORUS checkpoints found in {CKPT_DIR}")
    if model_arg in PRESETS:
        p = PRESETS[model_arg]
        if not p.ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found for preset '{model_arg}': {p.ckpt_path}")
        if not p.tok_path.exists():
            raise FileNotFoundError(f"Tokenizer not found for preset '{model_arg}': {p.tok_path}")
        return p
    # Custom checkpoint path with optional `.meta.json` sidecar
    cp = Path(model_arg)
    if not cp.exists():
        raise FileNotFoundError(f"Unknown model preset or missing file: {model_arg}")
    meta_p = cp.with_suffix(".meta.json")
    if not meta_p.exists():
        raise FileNotFoundError(f"Custom checkpoint requires sidecar metadata file: {meta_p}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    tok_raw = Path(meta["tok_path"])
    tok_resolved = tok_raw if tok_raw.is_absolute() else (meta_p.parent / tok_raw).resolve()
    return ModelPreset(
        name=cp.stem,
        desc=meta.get("desc", cp.stem),
        ckpt_path=cp,
        tok_path=tok_resolved,
        vocab_size=int(meta["vocab_size"]),
        dim=int(meta["dim"]),
        n_layers=int(meta["n_layers"]),
        n_heads=int(meta["n_heads"]),
        hidden_dim=int(meta["hidden_dim"]),
        max_seq_len=int(meta.get("max_seq_len", 1024)),
        deadzone=float(meta.get("deadzone", 0.65)),
        qk_norm=bool(meta.get("qk_norm", True)),
    )


class TorusReplSession:
    """Manages loaded model, hot-swappable FP32/Packed-INT4 GPU engine, and REPL state."""

    def __init__(self, preset: ModelPreset, mode: str = "packed_int4") -> None:
        self.gpu = get_gpu()
        if self.gpu is None:
            raise RuntimeError("RTX / CUDA GPU backend required for TorusReplSession")
        self.preset = preset
        self.mode = mode
        self.temperature = 0.20
        self.top_k = 24
        self.rep_penalty = 1.18
        self.max_tokens = 128
        self.keep_kv = False
        self.stop_at_top_level = True
        self.last_prompt = ""
        self.last_completion = ""

        t0 = time.perf_counter()
        self.tok = ByteBPETokenizer.load(preset.tok_path)
        # Load master FP32 weights on CPU RAM so GPU VRAM holds ONLY the packed inference engine!
        self.model = TorusTransformerLM(
            vocab_size=preset.vocab_size,
            dim=preset.dim,
            n_layers=preset.n_layers,
            n_heads=preset.n_heads,
            hidden_dim=preset.hidden_dim,
            split_lattice=True,
            bits=4,
            deadzone=preset.deadzone,
            refresh_every=1,
            qk_norm=preset.qk_norm,
            device="cpu",
            use_tc=False,
            precision="tf32",
            seed=2026,
        )
        load_checkpoint(self.model, preset.ckpt_path)
        self.engine = TorusInferenceEngine(
            self.model, mode=mode, max_seq_len=preset.max_seq_len, deadzone=preset.deadzone
        )
        self.load_sec = time.perf_counter() - t0

    def switch_mode(self, new_mode: str) -> None:
        if new_mode not in ("packed_int4", "fp32"):
            raise ValueError("Mode must be 'packed_int4' or 'fp32'")
        if new_mode == self.mode:
            return
        old_mode = self.mode
        self.engine.close()
        del self.engine
        gc.collect()
        self.gpu.empty_cache()
        try:
            self.engine = TorusInferenceEngine(
                self.model, mode=new_mode, max_seq_len=self.preset.max_seq_len, deadzone=self.preset.deadzone
            )
            self.mode = new_mode
        except Exception:
            # Recover previous working mode so session remains usable
            self.engine = TorusInferenceEngine(
                self.model, mode=old_mode, max_seq_len=self.preset.max_seq_len, deadzone=self.preset.deadzone
            )
            raise

    def complete(
        self,
        prompt: str,
        stream: bool = True,
        kv_compress_rank: int | None = None,
        seed: int = 42,
    ) -> tuple[str, dict[str, float | int | str]]:
        # Strip trailing bare newline after `def ...:` so Python BPE naturally emits `\n    `!
        clean_prompt = prompt.rstrip("\n") if prompt.rstrip(" \t").endswith(":\n") or prompt.endswith(":\n") else prompt
        pids = self.tok.encode(clean_prompt)
        reset = not self.keep_kv
        ctx_before = 0 if reset else self.engine.cur_pos
        rng = np.random.default_rng(seed)

        # Prefill + stream decode timing
        t0 = time.perf_counter()
        t_first: float | None = None
        gen_ids: list[int] = []
        utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        decoded_parts: list[str] = []
        is_py_def = clean_prompt.lstrip().startswith(("def ", "async def ", "class ")) and clean_prompt.rstrip().endswith(":")

        if stream:
            print(clean_prompt, end="", flush=True)

        for nxt in self.engine.generate_stream(
            pids,
            max_new_tokens=self.max_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            rep_penalty=self.rep_penalty,
            compress_prefix_rank=kv_compress_rank,
            reset=reset,
            rng=rng,
        ):
            if t_first is None:
                t_first = time.perf_counter()
            gen_ids.append(nxt)
            delta = utf8_dec.decode(self.tok._vocab_bytes[int(nxt)], final=False)
            if delta:
                decoded_parts.append(delta)
                if stream:
                    print(delta, end="", flush=True)

            # Smart stop at next top-level block when completing a single Python def/class!
            if self.stop_at_top_level and is_py_def and len(gen_ids) >= 16 and (len(gen_ids) % 4 == 0):
                decoded = "".join(decoded_parts)
                body = decoded.lstrip("\n")
                lines = body.splitlines()
                seen_ind = False
                should_stop = False
                for ln in lines[:-1]:
                    if not ln.strip():
                        continue
                    if ln[0] in (" ", "\t"):
                        seen_ind = True
                    elif seen_ind:
                        should_stop = True
                        break
                if should_stop:
                    break

        tail = utf8_dec.decode(b"", final=True)
        if tail:
            decoded_parts.append(tail)
            if stream:
                print(tail, end="", flush=True)

        self.gpu.synchronize()
        t_end = time.perf_counter()
        if stream:
            print("", flush=True)

        full_gen = "".join(decoded_parts)
        self.last_prompt = clean_prompt
        self.last_completion = full_gen

        n_tok = len(gen_ids)
        prefill_ms = 1000.0 * ((t_first - t0) if t_first is not None else (t_end - t0))
        decode_s = (t_end - t_first) if (t_first is not None and n_tok > 1) else max(1e-6, t_end - t0)
        decode_tok_s = max(1, n_tok - 1) / max(1e-6, decode_s) if n_tok > 1 else n_tok / max(1e-6, decode_s)
        total_ms = 1000.0 * (t_end - t0)

        meta: dict[str, float | int | str] = {
            "mode": self.mode,
            "weight_mb": round(self.engine.transformer_weight_mb, 1),
            "n_tokens": n_tok,
            "prefill_ms": round(prefill_ms, 1),
            "total_ms": round(total_ms, 1),
            "decode_tok_s": round(decode_tok_s, 1),
            "ctx_start": ctx_before,
            "ctx_end": self.engine.cur_pos,
            "max_ctx": self.engine.max_seq_len,
        }
        return full_gen, meta

    def check_last_ast(self) -> tuple[bool, str]:
        src = self.last_prompt + self.last_completion
        # Extract up to first top-level line after indented body if it starts with def/class
        lines = src.splitlines()
        trimmed: list[str] = []
        seen_def = False
        seen_ind = False
        for ln in lines:
            if not seen_def:
                trimmed.append(ln)
                if ln.startswith(("def ", "async def ", "class ")):
                    seen_def = True
            else:
                if not ln.strip():
                    trimmed.append(ln)
                elif ln[0] in (" ", "\t"):
                    seen_ind = True
                    trimmed.append(ln)
                elif seen_ind:
                    break
                else:
                    trimmed.append(ln)
        candidate = "\n".join(trimmed) + "\n"
        try:
            tree = ast.parse(candidate)
            stmts = [type(n).__name__ for n in ast.walk(tree) if isinstance(n, ast.stmt)]
            return True, f"PASS ({len(stmts)} AST statements)"
        except SyntaxError as e:
            return False, f"SyntaxError line {e.lineno}: {e.msg}"

    def run_live_bench(self, n_prompt: int = 256, n_gen: int = 128) -> None:
        print(f"\n[Bench] Live C/CUDA-Graph Packed-INT4 vs. FP32 Decode on {self.preset.name} ({self.model.param_count()/1e6:.1f}M params)...")
        orig_mode = self.mode
        ids = (list(range(256, min(self.preset.vocab_size, 512))) * 2)[:n_prompt]
        res_stream = {}
        res_burst = {}
        for m in ("fp32", "packed_int4"):
            self.switch_mode(m)
            # 1. Interactive streaming mode (logits copied to host every token for sampling/REPL)
            self.engine.reset_cache()
            lg = self.engine.prefill(ids)
            tok = int(np.argmax(lg))
            self.gpu.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_gen):
                lg = self.engine.decode_token(tok)
                tok = int(np.argmax(lg))
            self.gpu.synchronize()
            dt_s = (time.perf_counter() - t0) / n_gen
            res_stream[m] = (self.engine.transformer_weight_mb, dt_s * 1000.0, 1.0 / dt_s)

            # 2. Zero-sync on-GPU CUDA-Graph greedy burst mode
            self.engine.reset_cache()
            lg = self.engine.prefill(ids)
            tok = int(np.argmax(lg))
            self.gpu.synchronize()
            t0 = time.perf_counter()
            _ = self.engine.decode_greedy_burst(tok, n_gen)
            self.gpu.synchronize()
            dt_b = (time.perf_counter() - t0) / n_gen
            res_burst[m] = (self.engine.transformer_weight_mb, dt_b * 1000.0, 1.0 / dt_b)

            cg_str = "CUDA-Graph" if self.engine.using_cuda_graph else "C-Loop"
            print(
                f"  {m:<12s} ({cg_str}) | VRAM={res_stream[m][0]:5.1f} MB | "
                f"Stream: {res_stream[m][1]:5.3f} ms ({res_stream[m][2]:7.1f} tok/s) | "
                f"Burst: {res_burst[m][1]:5.3f} ms ({res_burst[m][2]:7.1f} tok/s)"
            )
        v_ratio = res_stream["fp32"][0] / res_stream["packed_int4"][0]
        s_ratio = res_stream["packed_int4"][2] / res_stream["fp32"][2]
        b_ratio = res_burst["packed_int4"][2] / res_burst["fp32"][2]
        print(
            f"  => Packed-INT4 + CSR 2^q K: {v_ratio:.2f}x smaller VRAM | "
            f"Stream {s_ratio:.2f}x vs FP32 | Burst {b_ratio:.2f}x vs FP32\n"
        )
        self.switch_mode(orig_mode)

    def print_banner(self) -> None:
        p = self.preset
        cg_tag = "CUDA-Graph=ON" if self.engine.using_cuda_graph else "C-Loop"
        print("=" * 84)
        print(f"  TORUS v3 Local GPU REPL  |  {self.gpu.device_name} ({self.gpu.arch})")
        print(f"  Model : {p.name} ({self.model.param_count()/1e6:.1f}M params, {p.n_layers}L D={p.dim} H={p.n_heads} V={p.vocab_size} T={p.max_seq_len})")
        print(f"  Engine: {self.mode} [{cg_tag}] | Weight VRAM={self.engine.transformer_weight_mb:.1f} MB | Sparse 2^q K={self.engine.total_k_nnz:,} | Loaded in {self.load_sec:.2f}s")
        print(f"  Decode: temp={self.temperature} top_k={self.top_k} rep={self.rep_penalty} max={self.max_tokens} keep_kv={'on' if self.keep_kv else 'off'}")
        print("  Commands: /help  /paste  /mode fp32|packed_int4  /kv compress [r]  /ast  /bench  /quit")
        print("=" * 84)


def run_interactive(session: TorusReplSession) -> None:
    session.print_banner()
    turn = 0
    while True:
        try:
            line = input("\ntorus> ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting TORUS REPL.")
            break
        cmd = line.strip()
        if not cmd:
            continue
        if cmd in ("/quit", "/exit", "exit", "quit"):
            break
        if cmd == "/help":
            print(
                "  /paste                 Enter multi-line prompt mode (finish with a line containing END)\n"
                "  /mode packed_int4|fp32 Hot-swap GPU decode engine between Packed-INT4+CSR and FP32\n"
                "  /kv compress [rank]    Compress live VRAM KV-cache in-place via TwoErrorKVCache (default r=48)\n"
                "  /keep on|off           Toggle persistent multi-turn KV-cache across prompts\n"
                "  /ast                   Validate last Python completion with `ast.parse()`\n"
                "  /temp <f>              Set sampling temperature (0 = greedy argmax)\n"
                "  /rep <f>               Set repetition penalty (e.g. 1.18)\n"
                "  /max <n>               Set max generated tokens\n"
                "  /bench                 Run live FP32 vs Packed-INT4 decode benchmark on this model\n"
                "  /stats                 Print model, VRAM, and KV-cache statistics\n"
                "  /reset                 Reset live KV-cache\n"
                "  /quit                  Exit"
            )
            continue
        if cmd == "/reset":
            session.engine.reset_cache()
            print("  [KV-cache cleared]")
            continue
        if cmd == "/stats":
            print(
                f"  mode={session.mode} | weight_vram={session.engine.transformer_weight_mb:.1f} MB | "
                f"sparse_k={session.engine.total_k_nnz:,} | kv_pos={session.engine.cur_pos}/{session.engine.max_seq_len} | "
                f"temp={session.temperature} rep={session.rep_penalty} max={session.max_tokens} keep_kv={session.keep_kv}"
            )
            continue
        if cmd == "/ast":
            ok, msg = session.check_last_ast()
            print(f"  [AST] {msg}")
            continue
        if cmd == "/bench":
            session.run_live_bench()
            continue
        if cmd.startswith("/mode "):
            nm = cmd.split(maxsplit=1)[1].strip()
            try:
                session.switch_mode(nm)
                print(f"  [Switched engine to {nm} | Weight VRAM={session.engine.transformer_weight_mb:.1f} MB]")
            except Exception as e:
                print(f"  [Error] {e}")
            continue
        if cmd.startswith("/kv"):
            parts = cmd.split()
            try:
                r = int(parts[2]) if len(parts) >= 3 else 48
                if r <= 0:
                    raise ValueError("rank must be > 0")
                st = session.engine.compress_kv_prefix(rank=r, factor_bits=8)
                print(f"  [TwoErrorKVCache r={r}] live prefix len={session.engine.cur_pos} -> {st['bpw']} bpw ({st['comp_x']}x compression, avg K_nnz={st['avg_k_nnz']})")
            except ValueError as e:
                print(f"  [Error] Invalid /kv rank: {e}")
            continue
        if cmd.startswith("/keep "):
            val = cmd.split(maxsplit=1)[1].strip().lower()
            session.keep_kv = val in ("on", "true", "1", "yes")
            print(f"  [Persistent multi-turn KV-cache: {'ON' if session.keep_kv else 'OFF'}]")
            continue
        if cmd.startswith("/temp "):
            try:
                val = float(cmd.split(maxsplit=1)[1])
                if val < 0.0:
                    raise ValueError("temperature must be >= 0.0")
                session.temperature = val
                print(f"  [temperature={session.temperature}]")
            except ValueError as e:
                print(f"  [Error] Invalid /temp value: {e}")
            continue
        if cmd.startswith("/rep "):
            try:
                val = float(cmd.split(maxsplit=1)[1])
                if val <= 0.0:
                    raise ValueError("rep_penalty must be > 0.0")
                session.rep_penalty = val
                print(f"  [rep_penalty={session.rep_penalty}]")
            except ValueError as e:
                print(f"  [Error] Invalid /rep value: {e}")
            continue
        if cmd.startswith("/max "):
            try:
                val = int(cmd.split(maxsplit=1)[1])
                if val <= 0:
                    raise ValueError("max_tokens must be > 0")
                session.max_tokens = val
                print(f"  [max_tokens={session.max_tokens}]")
            except ValueError as e:
                print(f"  [Error] Invalid /max value: {e}")
            continue

        prompt = line
        if cmd == "/paste":
            print("  [Paste mode: enter code/text, finish with a line containing END]")
            buf: list[str] = []
            while True:
                try:
                    pl = input("... ")
                except EOFError:
                    break
                if pl.strip() == "END":
                    break
                buf.append(pl)
            prompt = "\n".join(buf)
            if not prompt.strip():
                continue

        turn += 1
        print()
        _, meta = session.complete(prompt, stream=True, seed=42 + turn)
        ast_tag = ""
        if prompt.lstrip().startswith(("def ", "async def ", "class ")):
            ok, _ = session.check_last_ast()
            ast_tag = f" | AST={'PASS' if ok else 'FAIL'}"
        print(
            f"\n  [{meta['mode']} | {meta['weight_mb']} MB | {meta['n_tokens']} tok | "
            f"prefill {meta['prefill_ms']} ms | decode {meta['decode_tok_s']} tok/s | "
            f"ctx {meta['ctx_start']}->{meta['ctx_end']}/{meta['max_ctx']}{ast_tag}]"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="TORUS v3 Native Blackwell Packed-INT4 Code & Text REPL/CLI")
    ap.add_argument("--model", default="auto", help="Model preset ('auto', '120m', '43m', '43m-s2') or checkpoint path")
    ap.add_argument("--mode", default="packed_int4", choices=("packed_int4", "fp32"), help="GPU decode engine mode")
    ap.add_argument("--prompt", default=None, help="One-shot prompt string (exits after completion)")
    ap.add_argument("--file", default=None, help="Read one-shot prompt from a file")
    ap.add_argument("--max-tokens", type=int, default=128, help="Maximum tokens to generate")
    ap.add_argument("--temp", type=float, default=0.20, help="Sampling temperature (0.0 = deterministic greedy)")
    ap.add_argument("--rep", type=float, default=1.18, help="Repetition penalty")
    ap.add_argument("--top-k", type=int, default=24, help="Top-k sampling cutoff")
    ap.add_argument("--kv-compress", type=int, default=None, help="Compress prompt KV-cache in-place via TwoErrorKVCache(rank=R)")
    ap.add_argument("--check-ast", action="store_true", help="Run Python ast.parse() check after one-shot completion")
    ap.add_argument("--bench", action="store_true", help="Run live FP32 vs Packed-INT4 decode benchmark and exit")
    ap.add_argument("--no-stream", action="store_true", help="Disable real-time streaming output")
    args = ap.parse_args()

    preset = resolve_preset(args.model)
    session = TorusReplSession(preset, mode=args.mode)
    session.max_tokens = args.max_tokens
    session.temperature = args.temp
    session.rep_penalty = args.rep
    session.top_k = args.top_k

    if args.bench:
        session.print_banner()
        session.run_live_bench()
        return

    if args.prompt is not None or args.file is not None:
        prompt_text = Path(args.file).read_text(encoding="utf-8") if args.file else str(args.prompt)
        _, meta = session.complete(prompt_text, stream=not args.no_stream, kv_compress_rank=args.kv_compress)
        if args.no_stream:
            print(session.last_prompt + session.last_completion)
        ast_str = ""
        if args.check_ast:
            ok, msg = session.check_last_ast()
            ast_str = f" | AST: {msg}"
        print(
            f"\n[{meta['mode']} | {preset.name} | {meta['weight_mb']} MB VRAM | {meta['n_tokens']} tok | "
            f"prefill {meta['prefill_ms']} ms | decode {meta['decode_tok_s']} tok/s{ast_str}]",
            file=sys.stderr,
        )
        return

    run_interactive(session)


if __name__ == "__main__":
    main()
