#!/usr/bin/env python3
"""Sequential A/B benchmark comparing baseline Basalt vs newly built basalama binary.

Matches the exact protocol:
- Model: qwen4_35b_nvfp4 + Qwen4-35B-A3B-engram-Q8_0.gguf (via basalama reference loader)
- Inputs: short.tokens (59 tokens) and long.tokens (9,059 tokens)
- KV: 16,384 FP16, greedy (temperature=0), --spec 0, --prefill 512, --ple-io ram
- Sequence per engine: warm (short, 32), short (short, 256), long (long, 256)
- Profiling OFF (clean timing); records load time, first-token (prefill), decode TPS,
  ms/token, generated token IDs, and first diff index between baseline and new build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from basalama.catalog import ModelCatalog
from basalama.config import resolve_config
from basalama.modules import apply as apply_modules
from basalama.reference_loader import open_qwen4exp_reference
from basalama.runner import default_expert_profile, run_serve_tasks


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest().lower()


def load_tokens(path: Path) -> list[int]:
    return [int(x.strip()) for x in path.read_text(encoding="ascii").strip().split(",") if x.strip()]


def first_diff(a: list[int], b: list[int]) -> dict | None:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return {"index": i, "baseline": a[i], "new": b[i]}
    if len(a) != len(b):
        return {"index": n, "baseline_len": len(a), "new_len": len(b)}
    return None


def extract_placement_notes(log_lines: list[str]) -> list[str]:
    keep = []
    for ln in log_lines:
        low = ln.lower()
        if any(k in low for k in ("expert", "kv", "cache", "vram", "arena", "ple", "profile", "cuda", "graph")):
            keep.append(ln)
    return keep[:40]


def main() -> int:
    p = argparse.ArgumentParser(description="Sequential A/B benchmark: baseline Basalt vs new basalama build")
    p.add_argument("--baseline-exe", type=Path, required=True)
    p.add_argument("--new-exe", type=Path, required=True)
    p.add_argument("--short-tokens", type=Path, required=True)
    p.add_argument("--long-tokens", type=Path, required=True)
    p.add_argument("--model", default="qwen4_35b_nvfp4")
    p.add_argument("--engram", default="Qwen4-35B-A3B-engram-Q8_0.gguf")
    p.add_argument("--warm-new", type=int, default=32)
    p.add_argument("--gen-new", type=int, default=256)
    p.add_argument("--out-json", type=Path, default=REPO_ROOT / ".local" / "cache" / "ab_results.json")
    args = p.parse_args()

    short_ids = load_tokens(args.short_tokens)
    long_ids = load_tokens(args.long_tokens)
    assert len(short_ids) == 59, f"Expected 59 short tokens, got {len(short_ids)}"
    assert len(long_ids) == 9059, f"Expected 9059 long tokens, got {len(long_ids)}"

    cfg = resolve_config()
    cat = ModelCatalog(cfg)
    cat.refresh()
    model = cat.get(args.model)
    if not model:
        raise RuntimeError(f"Model not found: {args.model}")
    applied = apply_modules(cat, model, {"engram-module": args.engram})
    profile = default_expert_profile(model["arch"], model.get("layers"), model.get("expert_count"))

    tasks = [
        ("warm", short_ids, args.warm_new),
        ("short", short_ids, args.gen_new),
        ("long", long_ids, args.gen_new),
    ]

    summary: dict = {
        "inputs": {
            "short_count": len(short_ids),
            "short_sha256": sha256_file(args.short_tokens),
            "short_head_ids": short_ids[:8],
            "long_count": len(long_ids),
            "long_sha256": sha256_file(args.long_tokens),
            "long_head_ids": long_ids[:8],
        },
        "config": {
            "model_id": applied["id"],
            "engram": Path(applied["engram_path"]).name,
            "expert_profile": profile.name if profile else None,
            "kv": "fp16",
            "max_context": 16384,
            "prefill": 512,
            "spec": 0,
            "temperature": 0,
            "warm_new": args.warm_new,
            "gen_new": args.gen_new,
            "profiling": "off",
        },
        "runs": {},
    }

    with open_qwen4exp_reference(applied["path"], applied["engram_path"], cfg.cache_dir) as ref:
        print(
            f"[AB] Reference manifest ready ({ref.manifest_bytes} B, RAM {ref.dense_bytes + ref.hc8_bytes} B)",
            flush=True,
        )
        for label, exe in [("baseline", args.baseline_exe), ("new_build", args.new_exe)]:
            exe_sha = sha256_file(exe)
            print(f"\n[AB] Running {label}: {exe} (sha256={exe_sha[:16]}...)", flush=True)
            log_path = cfg.cache_dir / f"ab_{label}.log"
            res = run_serve_tasks(
                exe,
                ref.manifest_path,
                tasks,
                kv="fp16",
                max_context=16384,
                prefill=512,
                spec=0,
                expert_profile=profile,
                decode_timing=False,
                log_path=log_path,
            )
            run_data = {
                "engine": str(exe.resolve()),
                "sha256": exe_sha,
                "size_bytes": exe.stat().st_size,
                "load_s": round(res.load_s, 3),
                "ready_line": res.ready_line,
                "placement_notes": extract_placement_notes(res.log_lines),
                "tasks": {},
            }
            for tr in res.tasks:
                print(
                    f"  {tr.label:5s} | prompt={tr.prompt_tokens:4d} out={tr.output_tokens:3d} "
                    f"first_s={tr.first_token_s:.3f} decode_tps={tr.decode_tok_s:.2f} "
                    f"ms_tok={tr.ms_per_token:.2f} | {tr.done_line}",
                    flush=True,
                )
                run_data["tasks"][tr.label] = {
                    "prompt_tokens": tr.prompt_tokens,
                    "output_tokens": tr.output_tokens,
                    "first_token_s": round(tr.first_token_s, 4),
                    "total_s": round(tr.total_s, 4),
                    "decode_tok_s": round(tr.decode_tok_s, 3),
                    "ms_per_token": round(tr.ms_per_token, 4),
                    "done_line": tr.done_line,
                    "token_ids": tr.token_ids,
                }
            summary["runs"][label] = run_data

    # Compare generated token IDs and performance deltas
    diffs = {}
    for tname in ("warm", "short", "long"):
        b_t = summary["runs"]["baseline"]["tasks"][tname]
        n_t = summary["runs"]["new_build"]["tasks"][tname]
        diffs[tname] = {
            "first_token_diff": first_diff(b_t["token_ids"], n_t["token_ids"]),
            "tps_delta": round(n_t["decode_tok_s"] - b_t["decode_tok_s"], 3),
            "tps_pct": round((n_t["decode_tok_s"] - b_t["decode_tok_s"]) / b_t["decode_tok_s"] * 100.0, 2)
            if b_t["decode_tok_s"] > 0
            else 0.0,
            "ms_tok_delta": round(n_t["ms_per_token"] - b_t["ms_per_token"], 4),
        }
    summary["comparison"] = diffs

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[AB] Summary saved to {args.out_json}")
    print(json.dumps(diffs, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
