"""Named execution presets for basalama (stored in .local/presets.json, Git-excluded)."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from .config import LOCAL_DIR

DEFAULT_PRESETS_PATH = LOCAL_DIR / "presets.json"


class PresetStore:
    def __init__(self, path: Path = DEFAULT_PRESETS_PATH):
        self.path = path

    def list_presets(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8-sig"))
            rows = data.get("presets", []) if isinstance(data, dict) else []
            return rows if isinstance(rows, list) else []
        except (OSError, ValueError):
            return []

    def _write(self, rows: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(json.dumps({"version": 1, "presets": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.path)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    def get(self, preset_id: str) -> Optional[dict[str, Any]]:
        for row in self.list_presets():
            if row.get("id") == preset_id or row.get("name") == preset_id:
                return row
        return None

    def save(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = str(payload.get("name") or "").strip()
        if not name or len(name) > 100:
            raise ValueError("프리셋 이름은 1~100자여야 합니다.")
        model_id = str(payload.get("model_id") or "").strip()
        if not model_id:
            raise ValueError("프리셋에 대상 모델(model_id)이 필요합니다.")

        rows = self.list_presets()
        pid = str(payload.get("id") or "").strip() or f"preset-{uuid.uuid4().hex[:10]}"
        record = {
            "id": pid,
            "name": name,
            "model_id": model_id,
            "modules": dict(payload.get("modules") or {}),
            "kv": str(payload.get("kv") or "fp16"),
            "context": int(payload.get("context") or 16384),
            "spec_mode": str(payload.get("spec_mode") or "off"),
            "sampler": dict(payload.get("sampler") or {"temperature": 0.7, "top_p": 0.9, "top_k": 40}),
            "think": payload.get("think", True),
            "tps_limit": payload.get("tps_limit"),
            "updated_at": time.time(),
        }
        if isinstance(payload.get("expert_snapshot"), dict) and payload["expert_snapshot"]:
            record["expert_snapshot"] = payload["expert_snapshot"]
        if payload.get("layout_rows") is not None:
            record["layout_rows"] = payload["layout_rows"]
        if isinstance(payload.get("engine_settings"), dict) and payload["engine_settings"]:
            record["engine_settings"] = dict(payload["engine_settings"])
        rows = [r for r in rows if r.get("id") != pid and r.get("name") != name]
        rows.append(record)
        self._write(rows)
        return record

    def delete(self, preset_id: str) -> bool:
        rows = self.list_presets()
        kept = [r for r in rows if r.get("id") != preset_id and r.get("name") != preset_id]
        if len(kept) == len(rows):
            return False
        self._write(kept)
        return True
