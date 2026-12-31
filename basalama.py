#!/usr/bin/env python3
"""basalama CLI: config, model discovery, module inspection/validation, and Basalt reference generation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from basalama.catalog import ModelCatalog
from basalama.config import LOCAL_CONFIG_PATH, ensure_model_layout, load_local_config, resolve_config, save_local_config
from basalama.model_download import (
    DownloadCancelled,
    DownloadError,
    VALID_KINDS,
    curated_sources,
    download_hf_file,
    expand_shards,
    list_hf_files,
    resolve_target_path,
    suggest_kind,
    suggest_model_id,
    validate_model_id,
    validate_repo_id,
    validate_revision,
)
from basalama.modules import apply as apply_modules
from basalama.modules import basalt_expert_profile
from basalama.modules import view as view_modules
from basalama.reference_loader import open_model_reference
from basalama.runner import default_expert_profile, run_prompt_oneshot, run_serve_tasks


def _cmd_config(args: argparse.Namespace) -> int:
    if args.config_action == "set":
        updates: dict[str, object] = {}
        if args.set_models_dir:
            p = Path(args.set_models_dir).expanduser().resolve()
            if not p.is_dir():
                print(f"[ERROR] models_dir does not exist or is not a directory: {p}", file=sys.stderr)
                return 1
            updates["models_dir"] = p.as_posix()
        if args.reset_models_dir:
            updates["models_dir"] = None
        if args.set_modules_dir:
            p = Path(args.set_modules_dir).expanduser().resolve()
            if not p.is_dir():
                print(f"[ERROR] modules_dir does not exist or is not a directory: {p}", file=sys.stderr)
                return 1
            updates["modules_dir"] = p.as_posix()
        if args.reset_modules_dir:
            updates["modules_dir"] = None
        if args.add_models_dir or args.remove_models_dir or args.clear_extra_models_dirs:
            cur_extra = list(load_local_config(LOCAL_CONFIG_PATH).get("extra_models_dirs") or [])
            if args.clear_extra_models_dirs:
                cur_extra = []
            for raw in args.add_models_dir:
                p = Path(raw).expanduser().resolve()
                if not p.is_dir():
                    print(f"[ERROR] extra models dir does not exist or is not a directory: {p}", file=sys.stderr)
                    return 1
                ps = p.as_posix()
                if all(x.lower() != ps.lower() for x in cur_extra):
                    cur_extra.append(ps)
            for raw in args.remove_models_dir:
                p = Path(raw).expanduser().resolve().as_posix().lower()
                cur_extra = [x for x in cur_extra if Path(x).expanduser().resolve().as_posix().lower() != p]
            updates["extra_models_dirs"] = cur_extra
        if args.set_bindings:
            p = Path(args.set_bindings).expanduser().resolve()
            if not p.is_file():
                print(f"[ERROR] mmproj bindings file does not exist: {p}", file=sys.stderr)
                return 1
            updates["readonly_mmproj_bindings"] = p.as_posix()
        if args.reset_bindings:
            updates["readonly_mmproj_bindings"] = None
        if not updates:
            print("[ERROR] No settings specified. Use --models-dir, --add-models-dir, --modules-dir, or --reset-*.", file=sys.stderr)
            return 1
        save_local_config(updates, LOCAL_CONFIG_PATH)
        print(f"[OK] Saved local config to {LOCAL_CONFIG_PATH}")

    cfg = resolve_config(models_dir_arg=args.models_dir, modules_dir_arg=args.modules_dir)
    info = {
        "local_config_path": str(LOCAL_CONFIG_PATH),
        "models_dir": str(cfg.models_dir),
        "models_dir_source": cfg.models_dir_source,
        "models_dir_exists": cfg.models_dir.is_dir(),
        "extra_models_dirs": [str(p) for p in cfg.extra_models_dirs],
        "all_models_dirs": [str(p) for p in cfg.all_models_dirs],
        "modules_dir": str(cfg.modules_dir),
        "modules_dir_source": cfg.modules_dir_source,
        "modules_dir_exists": cfg.modules_dir.is_dir(),
        "all_modules_dirs": [str(p) for p in cfg.all_modules_dirs],
        "cache_dir": str(cfg.cache_dir),
        "readonly_mmproj_bindings": str(cfg.readonly_mmproj_bindings) if cfg.readonly_mmproj_bindings else None,
        "engine_exe": str(cfg.default_engine_exe) if cfg.default_engine_exe else None,
        "engine_source": cfg.default_engine_source,
    }
    if getattr(args, "json", False):
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print(f"Config file:  {info['local_config_path']}")
        print(f"Models dir:   {info['models_dir']} (source={info['models_dir_source']}, exists={info['models_dir_exists']})")
        if info["extra_models_dirs"]:
            print(f"Extra models: {', '.join(info['extra_models_dirs'])}")
        print(f"Modules dir:  {info['modules_dir']} (source={info['modules_dir_source']}, exists={info['modules_dir_exists']})")
        print(f"Cache dir:    {info['cache_dir']}")
        print(f"Bindings:     {info['readonly_mmproj_bindings'] or 'none'}")
        print(f"Engine exe:   {info['engine_exe'] or 'not built'} (source={info['engine_source']})")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    cfg = resolve_config(models_dir_arg=args.models_dir, modules_dir_arg=args.modules_dir)
    catalog = ModelCatalog(cfg)
    models = catalog.refresh()

    if args.json:
        print(
            json.dumps(
                {
                    "models_dir": str(cfg.models_dir),
                    "models_dir_source": cfg.models_dir_source,
                    "modules_dir": str(cfg.modules_dir),
                    "modules_dir_source": cfg.modules_dir_source,
                    "models": list(models.values()),
                    "warnings": catalog.warnings,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    print(f"Models roots: {', '.join(str(p) for p in cfg.all_models_dirs)}")
    print(f"Modules dirs: {', '.join(str(p) for p in cfg.all_modules_dirs)}")
    print(f"Discovered models: {len(models)}")
    for mid, m in sorted(models.items(), key=lambda kv: kv[0].casefold()):
        jtag = " [junction]" if m.get("is_junction") else ""
        exps = f" experts={m['expert_count']}" if m.get("expert_count") else ""
        ple = " ple=yes" if m.get("ple") else ""
        fname = Path(m["path"]).name
        print(f"  - {mid:30s} arch={m['arch']:12s} layers={str(m.get('layers')):>3s}{exps}{ple}{jtag}  file={fname}")
    if catalog.warnings:
        print(f"Warnings ({len(catalog.warnings)}):")
        for w in catalog.warnings:
            print(f"  ! {w.get('folder')}: {w.get('reason')}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    cfg = resolve_config(models_dir_arg=args.models_dir, modules_dir_arg=args.modules_dir)
    catalog = ModelCatalog(cfg)
    catalog.refresh()
    model = catalog.get(args.model)
    if not model:
        print(f"[ERROR] Model not found: {args.model}", file=sys.stderr)
        return 2

    mv = view_modules(catalog, model)
    if args.json:
        print(json.dumps({"model": model, "modules_dir": str(cfg.modules_dir), "modules": mv}, ensure_ascii=False, indent=2))
        return 0

    print(f"Model:        {model['id']}")
    print(f"Modules root: {cfg.modules_dir} (source: {cfg.modules_dir_source})")
    print(f"  Arch:        {model['arch']} ({model.get('structure')})")
    print(f"  Path:        {model['path']}")
    if model.get("is_junction"):
        print(f"  Resolved:    {model['resolved_path']} (NTFS junction)")
    print(f"  Layers:      {model.get('layers')}  Experts: {model.get('expert_count')}  Types: {model.get('expert_types')}")
    print(f"  Embd/Ctx:    {model.get('embedding_length')} / {model.get('context_length')}")
    print(f"  PLE decl:    {bool(model.get('ple'))}  Engram embedded: {model.get('engram_embedded')}")
    print("  Applied by default for inference: none (explicit selection required)")
    for kind in ("engram", "mmproj", "mtp", "rank"):
        rows = mv[kind]
        print(f"\n  [{kind}] ({len(rows)} discovered):")
        for row in rows:
            print(f"    - {row['label']}  [{row['compatibility']}]  id={row['id']}")
            print(f"      reason: {row['reason']}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    cfg = resolve_config(models_dir_arg=args.models_dir, modules_dir_arg=args.modules_dir)
    catalog = ModelCatalog(cfg)
    catalog.refresh()
    model = catalog.get(args.model)
    if not model:
        print(f"[ERROR] Model not found: {args.model}", file=sys.stderr)
        return 2

    options = {
        "engram-module": args.engram,
        "mmproj-module": args.mmproj,
        "mtp-module": args.mtp,
        "rank-module": args.rank,
    }
    try:
        applied = apply_modules(catalog, model, options, allow_unchecked=args.allow_unchecked)
    except ValueError as exc:
        print(f"[REJECTED] {exc}", file=sys.stderr)
        return 1

    print(json.dumps({"status": "ok", "model_id": applied["id"], "applied_modules": applied["applied_modules"]}, ensure_ascii=False, indent=2))
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    cfg = resolve_config(models_dir_arg=args.models_dir, modules_dir_arg=args.modules_dir, engine_arg=args.engine)
    catalog = ModelCatalog(cfg)
    catalog.refresh()
    model = catalog.get(args.model)
    if not model:
        print(f"[ERROR] Model not found: {args.model}", file=sys.stderr)
        return 2

    options = {
        "engram-module": args.engram,
        "mmproj-module": args.mmproj,
        "mtp-module": args.mtp,
        "rank-module": args.rank,
    }
    try:
        applied = apply_modules(catalog, model, options, allow_unchecked=False)
    except ValueError as exc:
        print(f"[ERROR] Module validation failed: {exc}", file=sys.stderr)
        return 1

    if model["arch"] == "qwen4exp" and not applied.get("engram_path"):
        print("[ERROR] qwen4exp model requires an explicit compatible --engram module.", file=sys.stderr)
        return 2

    engine_exe = cfg.default_engine_exe
    if not engine_exe or not engine_exe.is_file():
        print("[ERROR] No Basalt executable found. Build with build.bat or pass --engine <path>.", file=sys.stderr)
        return 2

    selected_profile = args.expert_profile or applied.get("rank_path")
    try:
        profile = (basalt_expert_profile(Path(selected_profile), cfg.cache_dir,
                                         int(model.get("layers") or 0), int(model.get("expert_count") or 0))
                   if selected_profile else default_expert_profile(model["arch"], model.get("layers"), model.get("expert_count")))
    except (OSError, ValueError) as exc:
        print(f"[ERROR] Expert profile could not be prepared: {exc}", file=sys.stderr)
        return 1

    print(f"Engine:  {engine_exe} (source={cfg.default_engine_source})")
    print(f"Body:    {applied['id']} ({model['arch']}) -> {applied['path']}")
    print(f"Engram:  {applied.get('engram_path') or 'none'}")
    print(f"Profile: {profile if profile else 'none'}")

    with open_model_reference(applied, applied.get("engram_path"), cfg.cache_dir) as ref:
        print(
            f"Reference manifest: {ref.manifest_bytes} bytes; "
            f"RAM mapping: {ref.dense_bytes + ref.hc8_bytes} bytes (originals read-only)",
            flush=True,
        )
        if args.tokens_file:
            token_ids = [int(x.strip()) for x in Path(args.tokens_file).read_text(encoding="ascii").strip().split(",") if x.strip()]
            res = run_serve_tasks(
                engine_exe,
                ref.manifest_path,
                [("gen", token_ids, args.max_new)],
                kv=args.kv,
                max_context=args.max_context,
                prefill=args.prefill,
                spec=0,
                expert_profile=profile,
                decode_timing=args.decode_timing,
            )
            print(f"Engine READY ({res.load_s:.2f}s): {res.ready_line}")
            for tr in res.tasks:
                print(
                    f"[{tr.label}] prompt_tokens={tr.prompt_tokens} output_tokens={tr.output_tokens} "
                    f"first_token_s={tr.first_token_s:.3f} decode_tok_s={tr.decode_tok_s:.2f} "
                    f"ms_per_token={tr.ms_per_token:.2f} | {tr.done_line}"
                )
                print(f"First 16 token IDs: {tr.token_ids[:16]}")
            return 0
        else:
            prompt = args.prompt or "Hello! Reply in one short sentence."
            out = run_prompt_oneshot(
                engine_exe,
                ref.manifest_path,
                prompt,
                model_gguf_path=Path(applied["path"]),
                max_new=args.max_new,
                kv=args.kv,
                max_context=args.max_context,
                prefill=args.prefill if model["arch"] == "qwen4exp" else None,
                spec=0,
                expert_profile=profile,
                on_ready=ref.release_ram_mappings,
            )
            print(out["stdout"], end="")
            if out["stderr"]:
                print(out["stderr"], file=sys.stderr, end="")
            return int(out["returncode"])


def _fmt_bytes(n: int) -> str:
    val = float(max(0, int(n)))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{n} B"


def _cmd_init(args: argparse.Namespace) -> int:
    if args.use_default:
        save_local_config({"models_dir": None, "modules_dir": None}, LOCAL_CONFIG_PATH)
    cfg = resolve_config(models_dir_arg=args.models_dir, modules_dir_arg=args.modules_dir)
    created = ensure_model_layout(cfg.models_dir, cfg.modules_dir)
    if args.json:
        print(json.dumps({"ok": True, **created}, ensure_ascii=False, indent=2))
    else:
        print(f"[OK] Initialized standalone layout:")
        print(f"  Models dir:  {created['models_dir']} (source={cfg.models_dir_source})")
        print(f"  Modules dir: {created['modules_dir']} (source={cfg.modules_dir_source})")
        print("  Subfolders:  engram, mmproj, mtp, dflash, dspark, rank")
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    if args.presets:
        rows = curated_sources()
        if args.json:
            print(json.dumps({"presets": rows}, ensure_ascii=False, indent=2))
        else:
            print("Native `.basalt` pack repositories supported directly by basalama (Muse Glimmer / DeepSeek solo):")
            for r in rows:
                print(f"  - {r['repo']:44s}  {r['name']}")
            print("\nFor Qwen4Exp, Gemma 4, and Qwen3.5, download standard or NVFP4 `.gguf` files from any Hugging Face repo:")
            print("  basalama.bat download --repo <org/model-GGUF> --list")
        return 0

    if not args.repo:
        print("[ERROR] Pass --repo <org/repo> (or --presets to view curated repos).", file=sys.stderr)
        return 1

    try:
        repo = validate_repo_id(args.repo)
        rev = validate_revision(args.revision)
    except DownloadError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if args.list_files or not args.file:
        try:
            files = list_hf_files(repo, rev)
        except DownloadError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps({"repo": repo, "revision": rev, "files": files}, ensure_ascii=False, indent=2))
            return 0
        print(f"Repository: {repo}@{rev} ({len(files)} downloadable file(s))")
        for f in files:
            shard_note = f" [shard {f['shard_index']}/{f['shard_total']}]" if f["shard_total"] > 1 else ""
            print(f"  - {f['path']}  ({_fmt_bytes(f['size'])}, kind={f['suggested_kind']}){shard_note}")
        if not args.file:
            print("\nDownload example:")
            if files:
                ex = files[0]
                print(f'  basalama.bat download --repo "{repo}" --file "{ex["path"]}" --kind {ex["suggested_kind"]}')
        return 0

    cfg = resolve_config(models_dir_arg=args.models_dir, modules_dir_arg=args.modules_dir)
    ensure_model_layout(cfg.models_dir, cfg.modules_dir)

    try:
        selected_files = list(args.file)
        if args.all_shards:
            repo_files = [row["path"] for row in list_hf_files(repo, rev)]
            expanded: list[str] = []
            for f in selected_files:
                for s in expand_shards(repo_files, f):
                    if s not in expanded:
                        expanded.append(s)
            selected_files = expanded

        kind = args.kind or suggest_kind(selected_files[0])
        model_id = (
            validate_model_id(args.model_id or suggest_model_id(repo, selected_files[0]))
            if kind == "model"
            else None
        )
        results = []
        for idx, rel in enumerate(selected_files, 1):
            dest = resolve_target_path(
                cfg.models_dir,
                cfg.modules_dir,
                kind=kind,
                repo_file=rel,
                model_id=model_id,
                repo_id=repo,
            )
            print(f"[{idx}/{len(selected_files)}] {repo}@{rev}/{rel} -> {dest}", flush=True)

            def _prog(done_b: int, total_b: int, speed_bps: float) -> None:
                if args.json:
                    return
                mb_s = speed_bps / (1024 * 1024)
                if total_b > 0:
                    pct = 100.0 * done_b / total_b
                    print(f"\r  {_fmt_bytes(done_b)} / {_fmt_bytes(total_b)} ({pct:5.1f}%)  {mb_s:6.2f} MiB/s", end="", flush=True)
                else:
                    print(f"\r  {_fmt_bytes(done_b)}  {mb_s:6.2f} MiB/s", end="", flush=True)

            res = download_hf_file(repo, rel, dest, revision=rev, on_progress=_prog)
            if not args.json:
                print("", flush=True)
            results.append(res)

        if args.json:
            print(json.dumps({"ok": True, "kind": kind, "model_id": model_id, "downloaded": results}, ensure_ascii=False, indent=2))
        else:
            print(f"[OK] Downloaded {len(results)} file(s).")
            if model_id:
                print(f'Next: basalama.bat inspect "{model_id}"')
        return 0
    except (DownloadError, DownloadCancelled) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[CANCELLED] Partial `.part` file preserved; re-run the same command to resume.", file=sys.stderr)
        return 130


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="basalama", description="Basalt-based local inference manager with standalone model/module layout")
    p.add_argument("--models-dir", default=None, help="Override models directory for this run")
    p.add_argument("--modules-dir", "--attachments-dir", dest="modules_dir", default=None, help="Override modules (attachments) directory for this run")
    sub = p.add_subparsers(dest="command", required=True)

    sp_init = sub.add_parser("init", help="Create standalone models/ and modules_dir/{engram,mmproj,mtp,dflash,dspark,rank} folders")
    sp_init.add_argument("--use-default", action="store_true", help="Reset .local/local_config.json to use ./models and ./models/attachments")
    sp_init.add_argument("--json", action="store_true")
    sp_init.set_defaults(func=_cmd_init)

    sp_dl = sub.add_parser("download", help="Browse or download GGUF / .basalt models and modules directly from Hugging Face")
    sp_dl.add_argument("--presets", action="store_true", help="List curated official Basalt pack repositories")
    sp_dl.add_argument("--repo", default=None, help="Hugging Face repo ID (org/repo) or URL")
    sp_dl.add_argument("--revision", default="main", help="Git branch/tag/commit in HF repo (default: main)")
    sp_dl.add_argument("--list", dest="list_files", action="store_true", help="List downloadable files in --repo")
    sp_dl.add_argument("--file", action="append", default=[], help="File path inside --repo (repeatable)")
    sp_dl.add_argument("--kind", choices=list(VALID_KINDS), default=None, help="Target category (auto-detected if omitted)")
    sp_dl.add_argument("--model-id", default=None, help="Target folder name under models/ (for --kind model)")
    sp_dl.add_argument("--all-shards", action="store_true", help="Automatically include all sibling split GGUF shards")
    sp_dl.add_argument("--json", action="store_true")
    sp_dl.set_defaults(func=_cmd_download)

    sp_cfg = sub.add_parser("config", help="Show or configure local models/modules directories (.local/local_config.json)")
    cfg_sub = sp_cfg.add_subparsers(dest="config_action", required=True)

    sp_cfg_show = cfg_sub.add_parser("show", help="Show resolved paths and sources")
    sp_cfg_show.add_argument("--json", action="store_true")
    sp_cfg_show.set_defaults(func=_cmd_config)

    sp_cfg_set = cfg_sub.add_parser("set", help="Save local models_dir / extra_models_dirs / modules_dir in .local/local_config.json")
    sp_cfg_set.add_argument("--models-dir", dest="set_models_dir", default=None, help="Set primary models root directory")
    sp_cfg_set.add_argument("--reset-models-dir", action="store_true", help="Reset primary models_dir to default (./models)")
    sp_cfg_set.add_argument("--add-models-dir", action="append", default=[], help="Add an extra models folder scanned alongside ./models (repeatable)")
    sp_cfg_set.add_argument("--remove-models-dir", action="append", default=[], help="Remove an extra models folder (repeatable)")
    sp_cfg_set.add_argument("--clear-extra-models-dirs", action="store_true", help="Clear all extra models folders")
    sp_cfg_set.add_argument("--modules-dir", "--attachments-dir", dest="set_modules_dir", default=None, help="Set modules (attachments) root directory")
    sp_cfg_set.add_argument("--reset-modules-dir", action="store_true", help="Reset modules_dir to default (<models_dir>/attachments)")
    sp_cfg_set.add_argument("--mmproj-bindings", dest="set_bindings", default=None, help="Set optional read-only mmproj-bindings.json path")
    sp_cfg_set.add_argument("--reset-mmproj-bindings", dest="reset_bindings", action="store_true", help="Remove readonly_mmproj_bindings")
    sp_cfg_set.add_argument("--json", action="store_true")
    sp_cfg_set.set_defaults(func=_cmd_config)

    sp_list = sub.add_parser("list", help="List discovered models")
    sp_list.add_argument("--json", action="store_true")
    sp_list.set_defaults(func=_cmd_list)

    sp_insp = sub.add_parser("inspect", help="Inspect model metadata and module compatibility")
    sp_insp.add_argument("model", help="Model ID (folder name under models/)")
    sp_insp.add_argument("--json", action="store_true")
    sp_insp.set_defaults(func=_cmd_inspect)

    sp_val = sub.add_parser("validate", help="Validate model + module selection without GPU")
    sp_val.add_argument("--model", required=True)
    sp_val.add_argument("--engram", default=None)
    sp_val.add_argument("--mmproj", default=None)
    sp_val.add_argument("--mtp", default=None)
    sp_val.add_argument("--rank", default=None)
    sp_val.add_argument("--allow-unchecked", action="store_true")
    sp_val.set_defaults(func=_cmd_validate)

    sp_gen = sub.add_parser("generate", help="Run generation via Basalt reference loader")
    sp_gen.add_argument("--model", required=True, help="Model ID (folder name under models/)")
    sp_gen.add_argument("--engram", default=None, help="Engram module ID, filename, or path")
    sp_gen.add_argument("--mmproj", default=None)
    sp_gen.add_argument("--mtp", default=None)
    sp_gen.add_argument("--rank", default=None)
    sp_gen.add_argument("--engine", default=None, help="Path to basalt.exe")
    sp_gen.add_argument("--prompt", default=None, help="Text prompt (one-shot CLI mode)")
    sp_gen.add_argument("--tokens-file", default=None, help="Comma-separated token IDs file (--serve mode)")
    sp_gen.add_argument("--max-new", type=int, default=32)
    sp_gen.add_argument("--max-context", type=int, default=16384)
    sp_gen.add_argument("--prefill", type=int, default=512)
    sp_gen.add_argument("--kv", choices=["fp16", "int8"], default="fp16")
    sp_gen.add_argument("--expert-profile", default=None)
    sp_gen.add_argument("--decode-timing", action="store_true")
    sp_gen.set_defaults(func=_cmd_generate)

    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
