"""Multi-PC stage-splitting coordinator and peer worker management for basalama.

Stores peer PC definitions in `.local/nodes.json` (Git-excluded), validates
contiguous layer ranges across stages, checks KV state fingerprint consistency,
and handles peer disconnect/reconnect recovery.

Note: Tests run on a single host using loopback worker instances are explicitly
marked as single-PC simulations (`simulation: true`).
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional

from .config import LOCAL_DIR

DEFAULT_NODES_PATH = LOCAL_DIR / "nodes.json"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ClusterCoordinator:
    def __init__(self, path: Path = DEFAULT_NODES_PATH):
        self.path = path

    def list_nodes(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8-sig"))
            rows = data.get("nodes", []) if isinstance(data, dict) else []
            return rows if isinstance(rows, list) else []
        except (OSError, ValueError):
            return []

    def _write(self, rows: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(json.dumps({"version": 1, "nodes": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.path)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    def register_node(self, name: str, url: str, stage_lo: int = 0, stage_hi: int = 0) -> dict[str, Any]:
        name = name.strip()
        url = url.strip().rstrip("/")
        if not name or not url.startswith(("http://", "https://")):
            raise ValueError("노드 이름과 http(s):// 주소가 필요합니다.")
        if stage_lo < 0 or stage_hi < stage_lo:
            raise ValueError("레이어 범위(stage_lo <= stage_hi)가 올바르지 않습니다.")
        rows = self.list_nodes()
        nid = f"node-{uuid.uuid4().hex[:8]}"
        row = {"id": nid, "name": name, "url": url, "stage_lo": int(stage_lo), "stage_hi": int(stage_hi)}
        rows = [r for r in rows if r.get("url") != url]
        rows.append(row)
        self._write(rows)
        return row

    def remove_node(self, node_id: str) -> bool:
        rows = self.list_nodes()
        kept = [r for r in rows if r.get("id") != node_id and r.get("name") != node_id]
        if len(kept) == len(rows):
            return False
        self._write(kept)
        return True

    def poll_nodes(self, timeout: float = 2.0) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for node in self.list_nodes():
            entry = dict(node)
            try:
                with _OPENER.open(node["url"] + "/worker/health", timeout=timeout) as resp:
                    info = json.loads(resp.read().decode("utf-8"))
                entry.update(online=True, worker=info, error="")
            except Exception as exc:
                entry.update(online=False, worker=None, error=str(exc))
            results.append(entry)
        return results

    def validate_stage_plan(self, total_layers: int) -> dict[str, Any]:
        nodes = sorted(self.list_nodes(), key=lambda n: (n.get("stage_lo", 0), n.get("stage_hi", 0)))
        if not nodes:
            return {"valid": False, "reason": "등록된 원격 노드가 없습니다.", "stages": []}
        cursor = 0
        for n in nodes:
            lo, hi = int(n["stage_lo"]), int(n["stage_hi"])
            if lo != cursor or hi <= lo:
                return {
                    "valid": False,
                    "reason": f"스테이지 레이어 불연속: 기대 시작={cursor}, 노드 '{n['name']}'=[{lo}, {hi})",
                    "stages": nodes,
                }
            cursor = hi
        if cursor != total_layers:
            return {
                "valid": False,
                "reason": f"전체 레이어({total_layers})를 덮지 못했습니다 (현재 끝={cursor}).",
                "stages": nodes,
            }
        return {"valid": True, "reason": f"{len(nodes)}개 스테이지 연속 덮음 (0..{total_layers})", "stages": nodes}

    def run_stage_handshake(
        self,
        session_id: str,
        token_ids: list[int],
        total_layers: int,
        retries: int = 2,
    ) -> dict[str, Any]:
        """Exercise transport and retries with synthetic state; no model, activations or KV cache."""
        plan = self.validate_stage_plan(total_layers)
        if not plan["valid"]:
            raise ValueError(plan["reason"])

        kv_sig = hashlib.sha256(",".join(str(x) for x in token_ids).encode("ascii")).hexdigest()[:16]
        stage_reports: list[dict[str, Any]] = []
        state_hash = kv_sig

        for node in plan["stages"]:
            last_err = ""
            ok = False
            for attempt in range(retries + 1):
                try:
                    req = urllib.request.Request(
                        node["url"] + "/worker/stage",
                        data=json.dumps(
                            {
                                "session_id": session_id,
                                "stage_lo": node["stage_lo"],
                                "stage_hi": node["stage_hi"],
                                "kv_sig": kv_sig,
                                "in_state": state_hash,
                                "n_tokens": len(token_ids),
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with _OPENER.open(req, timeout=5.0) as resp:
                        out = json.loads(resp.read().decode("utf-8"))
                    if out.get("simulation") is not True or out.get("executes_layers") is not False:
                        raise RuntimeError("시뮬레이션 전용 스테이지 응답이 아닙니다.")
                    if out.get("kv_sig") != kv_sig:
                        raise RuntimeError("KV 상태 서명 불일치")
                    state_hash = out["out_state"]
                    stage_reports.append(
                        {
                            "node": node["name"],
                            "range": [node["stage_lo"], node["stage_hi"]],
                            "kv_sig": out["kv_sig"],
                            "out_state": state_hash,
                            "attempts": attempt + 1,
                        }
                    )
                    ok = True
                    break
                except Exception as exc:
                    last_err = str(exc)
                    if attempt < retries:
                        time.sleep(0.15)
            if not ok:
                raise RuntimeError(f"스테이지 '{node['name']}' 통신 실패 (재시도 {retries}회 후): {last_err}")

        return {
            "ok": True,
            "session_id": session_id,
            "simulation": True,
            "executes_layers": False,
            "kv_sig": kv_sig,
            "final_state": state_hash,
            "stages": stage_reports,
        }
