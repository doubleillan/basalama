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
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional

from .config import LOCAL_DIR
from .status_worker import NoRedirect, STATUS_KEY, read_catalog, read_expert_report, read_status, registration_host, status_key

DEFAULT_NODES_PATH = LOCAL_DIR / "nodes.json"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


class ClusterCoordinator:
    def __init__(self, path: Path = DEFAULT_NODES_PATH):
        self.path = path
        self.monitor_key: bytes | None = None

    def list_nodes(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8-sig"))
            rows = data.get("nodes", []) if isinstance(data, dict) else []
            return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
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

    def register_node(self, name: str, url: str, stage_lo: int = 0, stage_hi: int = 0,
                      node_id: str | None = None) -> dict[str, Any]:
        name = name.strip()
        url = url.strip().rstrip("/")
        if not name:
            raise ValueError("노드 이름이 필요합니다.")
        registration_host(url)
        if stage_lo < 0 or stage_hi < stage_lo:
            raise ValueError("레이어 범위(stage_lo <= stage_hi)가 올바르지 않습니다.")
        rows = self.list_nodes()
        same_url = next((r for r in rows if r.get("url") == url), None)
        if node_id:
            if not any(r.get("id") == node_id for r in rows):
                raise ValueError("수정할 노드를 찾을 수 없습니다.")
            if same_url is not None and same_url.get("id") != node_id:
                raise ValueError("이미 다른 노드에 등록된 주소입니다.")
        nid = node_id or (same_url or {}).get("id") or f"node-{uuid.uuid4().hex[:8]}"
        existing = next((r for r in rows if r.get("id") == nid), None) or {}
        row = {"id": nid, "name": name, "url": url, "stage_lo": int(stage_lo), "stage_hi": int(stage_hi)}
        if existing.get("fallback_url"):
            row["fallback_url"] = existing["fallback_url"]
        for i, saved in enumerate(rows):
            if saved.get("id") == nid:
                rows[i] = row
                break
        else:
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

    def _candidate_urls(self, node: dict[str, Any]) -> list[str]:
        urls = [node["url"]]
        fb = node.get("fallback_url")
        if isinstance(fb, str) and fb.strip() and fb.strip().rstrip("/") not in urls:
            urls.append(fb.strip().rstrip("/"))
        return urls

    def poll_nodes(self, timeout: float = 2.0) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for node in self.list_nodes():
            entry = dict(node)
            last_exc: Exception | None = None
            for idx, url in enumerate(self._candidate_urls(node)):
                try:
                    t = min(timeout, 0.8) if (idx == 0 and node.get("fallback_url")) else timeout
                    if registration_host(url) == "127.0.0.1":
                        with _OPENER.open(url + "/worker/health", timeout=t) as resp:
                            info = json.loads(resp.read(16385).decode("utf-8"))
                        if (not isinstance(info, dict) or info.get("service") != "basalama-worker"
                                or info.get("stage_backend") != "simulation" or info.get("executes_layers") is not False):
                            raise ValueError("루프백 주소는 로컬 테스트 전용입니다.")
                    else:
                        info = read_status(url, self.monitor_key or status_key(os.environ.get(STATUS_KEY)), t)
                    entry.update(online=True, worker=info, error="", active_url=url)
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
            if last_exc is not None:
                entry.update(online=False, worker=None, error=str(last_exc))
            results.append(entry)
        return results

    def node_catalog(self, pc_id: str, timeout: float = 2.0) -> list[dict[str, Any]]:
        node = next((n for n in self.list_nodes() if n.get("id") == pc_id), None)
        if node is None:
            raise ValueError("등록된 PC를 선택하십시오.")
        key = self.monitor_key or status_key(os.environ.get(STATUS_KEY))
        last_exc: Exception | None = None
        for idx, url in enumerate(self._candidate_urls(node)):
            if registration_host(url) == "127.0.0.1":
                raise ValueError("루프백 시뮬레이션에서 모델 목록을 조회할 수 없습니다.")
            try:
                t = min(timeout, 0.8) if (idx == 0 and node.get("fallback_url")) else timeout
                return read_catalog(url, key, t)
            except Exception as exc:
                last_exc = exc
        raise last_exc

    def node_expert_report(self, pc_id: str, path: str, timeout: float = 1.5) -> Any:
        node = next((n for n in self.list_nodes() if n.get("id") == pc_id), None)
        if node is None:
            raise ValueError("Unknown worker.")
        key = self.monitor_key or status_key(os.environ.get(STATUS_KEY))
        last_exc: Exception | None = None
        for idx, url in enumerate(self._candidate_urls(node)):
            try:
                t = min(timeout, 0.7) if (idx == 0 and node.get("fallback_url")) else timeout
                return read_expert_report(url, path, key, t)
            except Exception as exc:
                last_exc = exc
        raise last_exc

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

        if any(registration_host(n["url"]) != "127.0.0.1" for n in plan["stages"]):
            raise ValueError("시뮬레이션 스테이지는 루프백에서만 실행할 수 있습니다.")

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
