(() => {
  const $ = (id) => document.getElementById(id);
  let selectedModelId = null;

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
      $("chip-engine").textContent = `엔진: ${st.phase || "idle"}`;
      $("chip-model").textContent = st.loaded ? `${st.model} (${st.kv}, ctx=${st.context})` : "로드된 모델 없음";
      $("engine-meta").textContent = st.loaded
        ? `실행 파일: ${st.engine_exe} | Engram: ${st.engram} | 로드 시간: ${st.load_s}s`
        : `실행 파일: ${p.engine_exe || "미빌드 (build.bat 실행 필요)"} (${p.engine_source})`;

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
    } catch (err) {
      showNotice(err.message, true);
    }
  }

  async function selectModel(modelId) {
    selectedModelId = modelId;
    document.querySelectorAll(".model-item").forEach((el) => {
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
    } catch (err) {
      showNotice(err.message, true);
    }
  };

  $("btn-reset-modules").onclick = async () => {
    try {
      await api("/paths", { reset_modules_dir: true });
      showNotice("모듈 폴더를 기본값(<models_dir>/attachments)으로 복원했습니다.");
      await refreshState();
    } catch (err) {
      showNotice(err.message, true);
    }
  };

  $("btn-save-mods").onclick = async () => {
    if (!selectedModelId) return;
    try {
      await api("/model-settings", { model: selectedModelId, settings: gatherModuleSettings() });
      showNotice("모듈 선택이 검증되어 저장되었습니다.");
    } catch (err) {
      showNotice(err.message, true);
    }
  };

  $("btn-load-model").onclick = async () => {
    if (!selectedModelId) return;
    const btn = $("btn-load-model");
    btn.disabled = true;
    showNotice(`모델 '${selectedModelId}' 로드 중... (약 30초 소요)`);
    try {
      const settings = gatherModuleSettings();
      await api("/model-settings", { model: selectedModelId, settings });
      await api("/load", {
        model: selectedModelId,
        engram: settings["engram-module"] !== "none" ? settings["engram-module"] : null,
        context: parseInt($("sel-ctx").value || "16384", 10),
        kv: $("sel-kv").value || "fp16",
      });
      showNotice(`모델 '${selectedModelId}' 로드 완료!`);
      await refreshState();
    } catch (err) {
      showNotice(err.message, true);
    } finally {
      btn.disabled = false;
    }
  };

  $("btn-unload").onclick = async () => {
    try {
      await api("/unload", {});
      showNotice("모델을 언로드했습니다.");
      await refreshState();
    } catch (err) {
      showNotice(err.message, true);
    }
  };

  $("btn-cancel").onclick = async () => {
    try {
      await api("/cancel", {});
      showNotice("생성 중단 신호(STOP)를 보냈습니다.");
    } catch (err) {
      showNotice(err.message, true);
    }
  };

  refreshState();
})();
