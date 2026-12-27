"""Pin model bytes for a private DeepSeek 1214 stage without copying weights.

Run independently for the local file on each machine::

    python -m basalama.deepseek_stage_pins front PATH_TO_FRONT_GGUF
    python -m basalama.deepseek_stage_pins rear PATH_TO_REAR_GGUF

Use the two printed hashes in front/rear order in both stage_pair settings.
Each first verification reads all local shards once. It does not trust a
transfer sidecar, load an engine, send data, or write model files.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import stat
from typing import TYPE_CHECKING

from .deepseek_handoff import CACHE_LAYER_CUT, LAYER_CUT

if TYPE_CHECKING:
    from .deepseek_stage_weights import NativeStageWeightPlan

FileSignature = tuple[int, int, int, int, int]


def _signature(info: os.stat_result) -> FileSignature:
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("DeepSeek stage source must be a regular file")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def source_signature(path: Path) -> FileSignature:
    return _signature(path.stat())


@dataclass(frozen=True, slots=True)
class SourceStamp:
    path: Path
    signature: FileSignature

    @classmethod
    def capture(cls, path: Path) -> SourceStamp:
        return cls(path, source_signature(path))

    def check(self) -> None:
        if source_signature(self.path) != self.signature:
            raise ValueError("DeepSeek stage source changed during preparation")


@lru_cache(maxsize=32)
def _fingerprint(stamps: tuple[SourceStamp, ...]) -> str:
    # Preserve the deployed pin format, including when a stage uses one shard.
    acc = hashlib.sha256()
    for stamp in stamps:
        with stamp.path.open("rb") as stream:
            before = _signature(os.fstat(stream.fileno()))
            # Windows may expose ctime differently through path and handle
            # queries. Compare that field only against the same query's result.
            if before[:4] != stamp.signature[:4]:
                raise ValueError("DeepSeek stage source changed before hashing")
            acc.update(hashlib.file_digest(stream, "sha256").digest())
            if _signature(os.fstat(stream.fileno())) != before:
                raise ValueError("DeepSeek stage source changed while hashing")
    for stamp in stamps:
        stamp.check()
    return acc.hexdigest()


@dataclass(frozen=True, slots=True)
class BoundStageSource:
    path: Path
    role: str
    plan: NativeStageWeightPlan
    stamps: tuple[SourceStamp, ...]
    cut: int = LAYER_CUT

    def check(self) -> None:
        for stamp in self.stamps:
            stamp.check()

    def pin(self) -> str:
        # lru_cache saves repeated full payload reads, never persisted to disk.
        # Check path identity/timestamps even on a cache hit. The source files
        # must remain immutable while the native worker holds them open.
        self.check()
        digest = _fingerprint(self.stamps)
        self.check()
        return digest


def bind_stage_source(path: str | Path, role: str, *, cut: int = LAYER_CUT,
                      engram: str | Path | None = None, modules_dir: Path | None = None) -> BoundStageSource:
    from .deepseek_stage_weights import plan_deepseek1214_stage_weights

    root = Path(path).resolve(strict=True)
    first = SourceStamp.capture(root)
    options = {}
    if engram is not None:
        options["engram"] = engram
    if modules_dir is not None and role == "front":
        options["modules_dir"] = modules_dir
    plan = plan_deepseek1214_stage_weights(root, role, cut=cut, **options)
    stamps = tuple(SourceStamp.capture(Path(p)) for p, _ in plan.shards)
    # A separate disk table is part of the pinned source but not a shard of the dense tensor recipe.
    if external := getattr(plan, "external_engram", None):
        stamps += (SourceStamp.capture(external),)
    signatures = getattr(plan, "source_signatures", ())
    if (not stamps or first != stamps[0] or
            any(stamp.signature[2] != size for stamp, (_, size) in zip(stamps[:len(plan.shards)], plan.shards, strict=True)) or
            (signatures and signatures != tuple(s.signature for s in stamps))):
        raise ValueError("DeepSeek stage source changed while reading its header")
    bound = BoundStageSource(root, role, plan, stamps, cut)
    bound.check()
    return bound


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("role", choices=("front", "rear"))
    parser.add_argument("gguf", type=Path, help="the local source GGUF for this role")
    parser.add_argument("--cut", type=int, choices=(LAYER_CUT, CACHE_LAYER_CUT), default=LAYER_CUT,
                        help="the first layer on the rear")
    parser.add_argument("--engram", type=Path, help="exact external GGUF table to pin with the front")
    parser.add_argument("--modules-dir", type=Path, help="shared attachment root containing engram/")
    args = parser.parse_args()
    try:
        print(bind_stage_source(args.gguf, args.role, cut=args.cut,
                                engram=args.engram, modules_dir=args.modules_dir).pin())
    except (OSError, ValueError) as exc:
        parser.exit(2, f"DeepSeek stage pin: {exc}\n")


if __name__ == "__main__":
    main()
