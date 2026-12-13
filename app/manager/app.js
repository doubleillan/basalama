(() => {
  const $ = (id) => document.getElementById(id);
  let selectedModelId = null;
  let isPaused = false;

  function showNotice(msg, isError = false) {
    const el = $("notice");
    el.textContent = msg;
    el.className = isError ? "error" : "";
    el.hidden = !msg;
  }

  async function api(path, body = null) {
    const opts = body === null
      ? { method: "GET" }
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
    const res = await fetch("/manager/api" + path, opts);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
    return data;
  }

  async function refreshState() {
    try {
      const data = await api("/state");
      const p = data.paths;
      $("input-models-dir").value = p.models_dir || "";
      $("models-src").textContent = p.models_dir_source || "";
      $("input-modules-dir").value = p.modules_dir_source === "models_dir/attachments" ? "" : (p.modules_dir || "");
      $("input-modules-dir").placeholder = p.models_dir ? `${p.models_dir}\\attachments` : "<models_dir>/attachments";
      $("modules-src").textContent = p.modules_dir_source || "";

      const st = data.status;
      isPaused = Boolean(st.paused);
      $("btn-pause").textContent = isPaused ? "재개" : "일시정지";
      $("input-tps").value = st.tps_limit ? String(st.tps_limit) : "";
      $("chip-engine").textContent = `엔진: ${st.phase || "idle"}${isPaused ? " (일시정지)" : ""}`;
      $("chip-model").textContent = st.loaded ? `${st.model} (${st.kv}, ctx=${st.context})` : "로드된 모델 없음";
      $("engine-meta").textContent = st.loaded
        ? `실행 파일: ${st.engine_exe} | Engram: ${st.engram || "none"} | Spec: ${st.spec_mode || "off"} | 로드: ${st.load_s}s`
        : `실행 파일: ${p.engine_exe || "미빌드 (build.bat 실행 필요)"} (${p.engine_source})`;

      const tel = data.telemetry || {};
      const g0 = (tel.gpus || [])[0];
      if (g0) {
        $("chip-vram").textContent = `VRAM: ${(g0.used_mib / 1024).toFixed(1)}/${(g0.total_mib / 1024).toFixed(1)} GiB (${g0.util_pct}%)`;
      }
      if (tel.ram) {
        $("chip-ram").textContent = `RAM: ${tel.ram.used_gib}/${tel.ram.total_gib} GiB (여유 ${tel.ram.free_gib} GiB)`;
      }
      if (tel.ssd) {
        $("tier-meta").textContent = `SSD 여유 — 모델 드라이브: ${tel.ssd.models.free_gib} GiB | 캐시 드라이브: ${tel.ssd.cache.free_gib} GiB`;
      }

      // Models
      const models = data.models || [];
      $("model-count").textContent = String(models.length);
      const list = $("models-list");
      list.innerHTML = "";
      for (const m of models) {
        const div = document.createElement("div");
        div.className = "model-item" + (m.id === selectedModelId ? " selected" : "");
        const j = m.is_junction ? " · junction" : "";
        const exp = m.expert_count ? ` · ${m.expert_count} experts` : "";
        div.innerHTML = `<div class="title">${m.id}</div><div class="meta">${m.arch} · ${m.layers || "?"}L${exp}${j}</div>`;
        div.onclick = () => selectModel(m.id);
        list.appendChild(div);
      }
      if (selectedModelId) await selectModel(selectedModelId);

      // Presets
      const plist = $("presets-list");
      plist.innerHTML = "";
      for (const pr of (data.presets || [])) {
        const div = document.createElement("div");
        div.className = "model-item";
        div.innerHTML = `<div class="title">${pr.name}</div><div class="meta">${pr.model_id} · ${pr.kv} · ctx=${pr.context} · spec=${pr.spec_mode || "off"}</div>
          <div class="buttons" style="margin-top:8px;"><button type="button" data-apply="${pr.id}">적용</button><button type="button" class="danger" data-del="${pr.id}">삭제</button></div>`;
        div.querySelector("[data-apply]").onclick = async (e) => {
          e.stopPropagation();
          showNotice(`프리셋 '${pr.name}' 적용 중...`);
          try { await api("/presets/apply", { id: pr.id }); showNotice(`프리셋 '${pr.name}' 적용 완료!`); await refreshState(); }
          catch (err) { showNotice(err.message, true); }
        };
        div.querySelector("[data-del]").onclick = async (e) => {
          e.stopPropagation();
          try { await api("/presets/delete", { id: pr.id }); showNotice(`프리셋 '${pr.name}' 삭제됨.`); await refreshState(); }
          catch (err) { showNotice(err.message, true); }
        };
        plist.appendChild(div);
      }

      // Multi-PC nodes
      const nlist = $("nodes-list");
      nlist.innerHTML = "";
      for (const n of (data.nodes || [])) {
        const div = document.createElement("div");
        div.className = "model-item";
        const badge = n.online ? `<span class="badge compatible">online</span>` : `<span class="badge incompatible">offline</span>`;
        div.innerHTML = `<div class="title">${n.name} ${badge}</div><div class="meta">${n.url} · layers [${n.stage_lo}, ${n.stage_hi})</div>
          <div class="buttons" style="margin-top:8px;"><button type="button" class="danger" data-rm="${n.id}">삭제</button></div>`;
        div.querySelector("[data-rm]").onclick = async () => {
          try { await api("/nodes/remove", { id: n.id }); await refreshState(); }
          catch (err) { showNotice(err.message, true); }
        };
        nlist.appendChild(div);
      }
    } catch (err) {
      showNotice(err.message, true);
    }
  }

  async function selectModel(modelId) {
    selectedModelId = modelId;
    document.querySelectorAll("#models-list .model-item").forEach((el) => {
      el.classList.toggle("selected", el.querySelector(".title").textContent === modelId);
    });
    try {
      const data = await api("/model", { model: modelId });
      const m = data.info;
      $("detail-card").hidden = false;
      $("detail-title").textContent = m.id;
      $("detail-sub").textContent = `${m.arch} | ${m.path}`;

      const groups = $("module-groups");
      groups.innerHTML = "";
      for (const kind of ["engram", "mmproj", "mtp", "rank"]) {
        const rows = (data.modules && data.modules[kind]) || [];
        const current = (data.settings && data.settings[kind + "-module"]) || "none";
        const box = document.createElement("div");
        box.className = "mod-group";
        let html = `<h3>${kind} (${rows.length})</h3>`;
        html += `<select data-kind="${kind}" style="width:100%;margin-bottom:8px;"><option value="none">사용 안 함 (none)</option>`;
        for (const r of rows) {
          const sel = r.id === current ? " selected" : "";
          html += `<option value="${r.id}"${sel}>${r.label} [${r.compatibility}]</option>`;
        }
        html += `</select>`;
        for (const r of rows) {
          html += `<div class="mod-row"><div>${r.label} <span class="badge ${r.compatibility}">${r.compatibility}</span></div><div class="mod-reason">${r.reason}</div></div>`;
        }
        box.innerHTML = html;
        groups.appendChild(box);
      }
    } catch (err) {
      showNotice(err.message, true);
    }
  }

  function gatherModuleSettings() {
    const settings = {};
    document.querySelectorAll("#module-groups select[data-kind]").forEach((sel) => {
      settings[sel.dataset.kind + "-module"] = sel.value;
    });
    return settings;
  }

  $("btn-refresh").onclick = () => { showNotice(""); refreshState(); };

  $("btn-save-paths").onclick = async () => {
    try {
      const modelsDir = $("input-models-dir").value.trim();
      const modulesDir = $("input-modules-dir").value.trim();
      const body = {};
      if (modelsDir) body.models_dir = modelsDir;
      if (modulesDir) body.modules_dir = modulesDir;
      else body.reset_modules_dir = true;
      await api("/paths", body);
      showNotice("폴더 경로를 저장하고 모델/모듈 목록을 다시 스캔했습니다.");
      await refreshState();
    } catch (err) { showNotice(err.message, true); }
  };

  $("btn-reset-modules").onclick = async () => {
    try {
      await api("/paths", { reset_modules_dir: true });
      showNotice("모듈 폴더를 기본값(<models_dir>/attachments)으로 복원했습니다.");
      await refreshState();
    } catch (err) { showNotice(err.message, true); }
  };

  $("btn-save-mods").onclick = async () => {
    if (!selectedModelId) return;
    try {
      await api("/model-settings", { model: selectedModelId, settings: gatherModuleSettings() });
      showNotice("모듈 선택이 검증되어 저장되었습니다.");
    } catch (err) { showNotice(err.message, true); }
  };

  $("btn-load-model").onclick = async () => {
    if (!selectedModelId) return;
    const btn = $("btn-load-model");
    btn.disabled = true;
    showNotice(`모델 '${selectedModelId}' 로드 중...`);
    try {
      const settings = gatherModuleSettings();
      await api("/model-settings", { model: selectedModelId, settings });
      await api("/load", {
        model: selectedModelId,
        engram: settings["engram-module"] !== "none" ? settings["engram-module"] : null,
        mmproj: settings["mmproj-module"] !== "none" ? settings["mmproj-module"] : null,
        mtp: settings["mtp-module"] !== "none" ? settings["mtp-module"] : null,
        rank: settings["rank-module"] !== "none" ? settings["rank-module"] : null,
        spec_mode: $("sel-spec").value || "off",
        context: parseInt($("sel-ctx").value || "16384", 10),
        kv: $("sel-kv").value || "fp16",
      });
      showNotice(`모델 '${selectedModelId}' 로드 완료!`);
      await refreshState();
    } catch (err) { showNotice(err.message, true); }
    finally { btn.disabled = false; }
  };

  $("btn-unload").onclick = async () => {
    try { await api("/unload", {}); showNotice("모델을 언로드했습니다."); await refreshState(); }
    catch (err) { showNotice(err.message, true); }
  };

  $("btn-cancel").onclick = async () => {
    try { await api("/cancel", {}); showNotice("생성 중단 신호(STOP)를 보냈습니다."); }
    catch (err) { showNotice(err.message, true); }
  };

  $("btn-pause").onclick = async () => {
    try {
      const res = await api("/pause", { paused: !isPaused });
      isPaused = Boolean(res.paused);
      $("btn-pause").textContent = isPaused ? "재개" : "일시정지";
      showNotice(isPaused ? "생성을 일시정지했습니다." : "생성을 재개했습니다.");
    } catch (err) { showNotice(err.message, true); }
  };

  $("btn-tps").onclick = async () => {
    try {
      const val = parseFloat($("input-tps").value || "0");
      await api("/tps", { tps_limit: val > 0 ? val : null });
      showNotice(val > 0 ? `TPS 제한을 ${val} tok/s로 설정했습니다.` : "TPS 제한을 해제했습니다.");
    } catch (err) { showNotice(err.message, true); }
  };

  $("btn-save-preset").onclick = async () => {
    if (!selectedModelId) { showNotice("먼저 모델을 선택하세요.", true); return; }
    const name = $("input-preset-name").value.trim();
    if (!name) { showNotice("프리셋 이름을 입력하세요.", true); return; }
    try {
      await api("/presets/save", {
        name,
        model_id: selectedModelId,
        modules: gatherModuleSettings(),
        kv: $("sel-kv").value || "fp16",
        context: parseInt($("sel-ctx").value || "16384", 10),
        spec_mode: $("sel-spec").value || "off",
        tps_limit: parseFloat($("input-tps").value || "0") || null,
      });
      $("input-preset-name").value = "";
      showNotice(`프리셋 '${name}' 저장 완료.`);
      await refreshState();
    } catch (err) { showNotice(err.message, true); }
  };

  $("btn-add-node").onclick = async () => {
    try {
      await api("/nodes/add", {
        name: $("node-name").value.trim(),
        url: $("node-url").value.trim(),
        stage_lo: parseInt($("node-lo").value || "0", 10),
        stage_hi: parseInt($("node-hi").value || "0", 10),
      });
      showNotice("원격 스테이지 노드를 등록했습니다.");
      await refreshState();
    } catch (err) { showNotice(err.message, true); }
  };

  refreshState();
})();
