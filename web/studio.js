(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    docId: null,
    filename: "",
    fullW: 0,
    fullH: 0,
    previewW: 0,
    previewH: 0,
    params: {},
    presets: {},
    faces: [],
    zoom: 1.0,
    panX: 0,
    panY: 0,
    splitEnabled: false,
    splitPct: 50,
    holdingBefore: false,
    clipEnabled: false,
    maskOverlayEnabled: false,
    twoUpEnabled: false,
    eyedropperMode: false,
    healingMode: false,
    cropMode: false,
    cropRect: { x: 0.05, y: 0.05, w: 0.9, h: 0.9 },
    activeCurve: "curve_rgb",
    activeHslBand: "red",
    selectedMaskIdx: 0,
    snapshots: [],
    compareALabel: "ORIGINAL",
    copiedParams: null,
    renderTimer: null,
    renderAbort: null,
    renderSeq: 0,
    renderInFlight: false,
    renderInFlightInteractive: false,
    renderQueued: false,
    queuedCommitLabel: null,
  };

  const paramControls = new Map();

  function initParamRows() {
    document.querySelectorAll(".param-row[data-param]").forEach((row) => {
      const key = row.dataset.param;
      const min = Number(row.dataset.min);
      const max = Number(row.dataset.max);
      const step = Number(row.dataset.step);
      const def = Number(row.dataset.default);
      const labelText = row.dataset.label;

      const lbl = document.createElement("span");
      lbl.className = "param-label";
      lbl.textContent = labelText;
      lbl.title = `Double-click to reset ${labelText} to ${def}`;

      const range = document.createElement("input");
      range.type = "range";
      range.className = "param-range";
      range.min = String(min);
      range.max = String(max);
      range.step = String(step);
      range.value = String(def);

      const num = document.createElement("input");
      num.type = "number";
      num.className = "param-num";
      num.min = String(min);
      num.max = String(max);
      num.step = String(step);
      num.value = String(def);

      row.append(lbl, range, num);
      paramControls.set(key, { range, num, def, label: labelText });

      const onLive = (val) => {
        const clamped = Math.max(min, Math.min(max, Number(val) || 0));
        range.value = String(clamped);
        num.value = step < 1 ? clamped.toFixed(2) : String(Math.round(clamped));
        state.params[key] = clamped;
        scheduleRender(null);
      };

      const onCommit = (val) => {
        const clamped = Math.max(min, Math.min(max, Number(val) || 0));
        range.value = String(clamped);
        num.value = step < 1 ? clamped.toFixed(2) : String(Math.round(clamped));
        state.params[key] = clamped;
        renderNow(`${labelText}: ${num.value}`);
      };

      range.addEventListener("input", () => onLive(range.value));
      range.addEventListener("change", () => onCommit(range.value));
      num.addEventListener("change", () => onCommit(num.value));
      lbl.addEventListener("dblclick", () => onCommit(def));
      range.addEventListener("dblclick", () => onCommit(def));
    });
  }

  function syncUIFromParams(params) {
    state.params = JSON.parse(JSON.stringify(params));
    paramControls.forEach((ctrl, key) => {
      const v = state.params[key] !== undefined ? Number(state.params[key]) : ctrl.def;
      ctrl.range.value = String(v);
      ctrl.num.value = Number(ctrl.range.step) < 1 ? v.toFixed(2) : String(Math.round(v));
    });
    $("chk-face-restore").checked = Boolean(state.params.face_restore);
    $("sel-upscale").value = state.params.upscale || "off";
    $("sel-ai-engine").value = state.params.ai_engine || "instant";
    $("sel-lut").value = state.params.lut_name || "none";
    if ($("sel-remove-bg")) $("sel-remove-bg").value = state.params.remove_bg || "off";
    if ($("sel-lens-profile")) $("sel-lens-profile").value = state.params.lens_profile || "off";
    if ($("tb-remove-bg")) $("tb-remove-bg").classList.toggle("is-checked", (state.params.remove_bg || "off") !== "off");
    syncHslUI();
    syncMaskUI();
    drawCurveCanvas();
    renderFaceInspector();
  }

  function closeMenus() {
    document.querySelectorAll(".menu-item.is-open").forEach((m) => m.classList.remove("is-open"));
  }
  document.querySelectorAll(".menu-trigger").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const item = btn.parentElement;
      const wasOpen = item.classList.contains("is-open");
      closeMenus();
      if (!wasOpen) item.classList.add("is-open");
    });
  });
  document.addEventListener("click", closeMenus);

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("is-active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("is-active"));
      btn.classList.add("is-active");
      $("pane-" + btn.dataset.tab).classList.add("is-active");
      if (btn.dataset.tab === "curves") drawCurveCanvas();
    });
  });

  const curveColorMap = {
    curve_rgb: "#e8e8e8",
    curve_r: "#ff5c5c",
    curve_g: "#4cd964",
    curve_b: "#4da3ff",
  };
  let draggingCurveIdx = -1;

  function getActiveCurvePoints() {
    if (!Array.isArray(state.params[state.activeCurve])) {
      state.params[state.activeCurve] = [[0, 0], [1, 1]];
    }
    return state.params[state.activeCurve];
  }

  function drawCurveCanvas() {
    const canvas = $("curve-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#08080b";
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = "#1d1d26";
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const gx = Math.round((w * i) / 4) + 0.5;
      const gy = Math.round((h * i) / 4) + 0.5;
      ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
    }

    ctx.strokeStyle = "#484848";
    ctx.beginPath(); ctx.moveTo(0, h); ctx.lineTo(w, 0); ctx.stroke();

    const pts = [...getActiveCurvePoints()].sort((a, b) => a[0] - b[0]);
    ctx.strokeStyle = curveColorMap[state.activeCurve] || "#ffffff";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const x = p[0] * w;
      const y = (1 - p[1]) * h;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    pts.forEach((p) => {
      const x = p[0] * w;
      const y = (1 - p[1]) * h;
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = "#000000";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
  }

  function curveCoords(e) {
    const rect = $("curve-canvas").getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, 1 - (e.clientY - rect.top) / rect.height));
    return [x, y];
  }

  $("curve-canvas").addEventListener("mousedown", (e) => {
    const [x, y] = curveCoords(e);
    const pts = getActiveCurvePoints();
    let hit = -1;
    pts.forEach((p, i) => {
      if (Math.hypot(p[0] - x, p[1] - y) < 0.06) hit = i;
    });
    if (hit === -1) {
      pts.push([x, y]);
      pts.sort((a, b) => a[0] - b[0]);
      hit = pts.findIndex((p) => p[0] === x && p[1] === y);
    }
    draggingCurveIdx = hit;
    drawCurveCanvas();
  });

  window.addEventListener("mousemove", (e) => {
    if (draggingCurveIdx === -1) return;
    const [x, y] = curveCoords(e);
    const pts = getActiveCurvePoints();
    if (draggingCurveIdx === 0) {
      pts[0] = [0, y];
    } else if (draggingCurveIdx === pts.length - 1) {
      pts[pts.length - 1] = [1, y];
    } else {
      const minX = pts[draggingCurveIdx - 1][0] + 0.02;
      const maxX = pts[draggingCurveIdx + 1][0] - 0.02;
      pts[draggingCurveIdx] = [Math.max(minX, Math.min(maxX, x)), y];
    }
    drawCurveCanvas();
    scheduleRender(null);
  });

  window.addEventListener("mouseup", () => {
    if (draggingCurveIdx !== -1) {
      draggingCurveIdx = -1;
      renderNow(`Curve (${state.activeCurve.replace("curve_", "").toUpperCase()})`);
    }
  });

  $("curve-canvas").addEventListener("dblclick", (e) => {
    const [x, y] = curveCoords(e);
    const pts = getActiveCurvePoints();
    for (let i = 1; i < pts.length - 1; i++) {
      if (Math.hypot(pts[i][0] - x, pts[i][1] - y) < 0.06) {
        pts.splice(i, 1);
        drawCurveCanvas();
        renderNow("Curve Point Removed");
        break;
      }
    }
  });

  document.querySelectorAll(".curve-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".curve-tab").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      state.activeCurve = btn.dataset.curve;
      drawCurveCanvas();
    });
  });

  $("btn-curve-reset").addEventListener("click", () => {
    state.params[state.activeCurve] = [[0, 0], [1, 1]];
    drawCurveCanvas();
    renderNow("Reset Curve");
  });

  function getHslBand() {
    if (!state.params.hsl) state.params.hsl = {};
    if (!state.params.hsl[state.activeHslBand]) {
      state.params.hsl[state.activeHslBand] = { h: 0, s: 0, l: 0 };
    }
    return state.params.hsl[state.activeHslBand];
  }

  function syncHslUI() {
    const b = getHslBand();
    ["h", "s", "l"].forEach((ch) => {
      $("hsl-" + ch).value = String(Math.round(b[ch] || 0));
      $("hsl-" + ch + "-num").value = String(Math.round(b[ch] || 0));
    });
  }

  document.querySelectorAll(".hsl-band-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".hsl-band-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      state.activeHslBand = btn.dataset.band;
      syncHslUI();
    });
  });

  ["h", "s", "l"].forEach((ch) => {
    const r = $("hsl-" + ch);
    const n = $("hsl-" + ch + "-num");
    r.addEventListener("input", () => {
      const v = Number(r.value) || 0;
      n.value = String(v);
      getHslBand()[ch] = v;
      scheduleRender(null);
    });
    const commit = (val) => {
      const v = Math.max(-100, Math.min(100, Number(val) || 0));
      r.value = String(v);
      n.value = String(v);
      getHslBand()[ch] = v;
      renderNow(`HSL ${state.activeHslBand} ${ch.toUpperCase()}: ${v}`);
    };
    r.addEventListener("change", () => commit(r.value));
    n.addEventListener("change", () => commit(n.value));
  });

  $("btn-hsl-reset").addEventListener("click", () => {
    state.params.hsl[state.activeHslBand] = { h: 0, s: 0, l: 0 };
    syncHslUI();
    renderNow(`Reset HSL ${state.activeHslBand}`);
  });

  const MASK_LABELS = {
    background: "Auto Background",
    subject: "Auto Subject",
    face: "Auto Faces",
    radial: "Radial Gradient",
    linear: "Linear Gradient",
  };

  function getMasks() {
    if (!Array.isArray(state.params.masks)) state.params.masks = [];
    return state.params.masks;
  }

  function getSelectedMask() {
    const list = getMasks();
    if (!list.length) return null;
    if (state.selectedMaskIdx < 0 || state.selectedMaskIdx >= list.length) state.selectedMaskIdx = 0;
    return list[state.selectedMaskIdx];
  }

  function syncMaskUI() {
    const list = getMasks();
    const box = $("mask-layer-list");
    const editor = $("mask-editor-box");
    if (!list.length) {
      box.innerHTML = `<div style="padding:6px;color:#666;">No mask layers. Click + Add above.</div>`;
      editor.style.opacity = "0.45";
      editor.style.pointerEvents = "none";
      return;
    }
    editor.style.opacity = "1";
    editor.style.pointerEvents = "auto";
    if (state.selectedMaskIdx >= list.length) state.selectedMaskIdx = list.length - 1;

    box.innerHTML = "";
    list.forEach((m, idx) => {
      const row = document.createElement("div");
      row.className = "layer-item" + (idx === state.selectedMaskIdx ? " is-selected" : "");
      const enabled = m.enabled !== false;
      row.innerHTML = `
        <div class="layer-item-left">
          <input type="checkbox" ${enabled ? "checked" : ""} />
          <span>${m.name || MASK_LABELS[m.type] || m.type}</span>
        </div>
        <div class="layer-item-btns">
          <button type="button" class="mini-btn">Del</button>
        </div>
      `;
      row.addEventListener("click", (e) => {
        if (e.target.tagName === "INPUT" || e.target.tagName === "BUTTON") return;
        state.selectedMaskIdx = idx;
        syncMaskUI();
        if (state.maskOverlayEnabled) refreshMaskOverlay();
      });
      row.querySelector("input").addEventListener("change", (e) => {
        m.enabled = e.target.checked;
        renderNow(`Mask ${idx + 1}: ${m.enabled ? "On" : "Off"}`);
      });
      row.querySelector("button").addEventListener("click", () => {
        list.splice(idx, 1);
        state.selectedMaskIdx = Math.max(0, Math.min(state.selectedMaskIdx, list.length - 1));
        syncMaskUI();
        renderNow("Removed Mask Layer");
      });
      box.appendChild(row);
    });

    const cur = getSelectedMask();
    if (!cur) return;
    $("chk-mask-invert").checked = Boolean(cur.invert);
    [
      ["mask-bokeh", "bokeh", 0],
      ["mask-exp", "exposure", 2],
      ["mask-warmth", "warmth", 0],
      ["mask-clarity", "clarity", 0],
      ["mask-sat", "saturation", 0],
    ].forEach(([id, key, dec]) => {
      const v = Number(cur[key] || 0);
      $(id).value = String(v);
      $(id + "-num").value = dec ? v.toFixed(dec) : String(Math.round(v));
    });
  }

  $("btn-add-mask").addEventListener("click", () => {
    const mtype = $("sel-add-mask-type").value;
    const list = getMasks();
    const layer = {
      name: `${MASK_LABELS[mtype] || mtype} #${list.length + 1}`,
      type: mtype,
      enabled: true,
      invert: false,
      exposure: mtype === "background" ? -0.25 : 0.0,
      warmth: 0.0,
      clarity: 0.0,
      saturation: 0.0,
      bokeh: mtype === "background" ? 35 : 0,
      cx: 0.5, cy: 0.5, rx: 0.35, ry: 0.35, feather: 0.45,
      x1: 0.5, y1: 0.0, x2: 0.5, y2: 0.55,
    };
    list.push(layer);
    state.selectedMaskIdx = list.length - 1;
    syncMaskUI();
    renderNow(`Added Mask: ${layer.name}`);
  });

  $("chk-mask-invert").addEventListener("change", (e) => {
    const m = getSelectedMask();
    if (!m) return;
    m.invert = e.target.checked;
    renderNow("Mask Invert");
  });

  [
    ["mask-bokeh", "bokeh", 0],
    ["mask-exp", "exposure", 2],
    ["mask-warmth", "warmth", 0],
    ["mask-clarity", "clarity", 0],
    ["mask-sat", "saturation", 0],
  ].forEach(([id, key, dec]) => {
    const r = $(id);
    const n = $(id + "-num");
    r.addEventListener("input", () => {
      const m = getSelectedMask();
      if (!m) return;
      const v = Number(r.value) || 0;
      n.value = dec ? v.toFixed(dec) : String(Math.round(v));
      m[key] = v;
      scheduleRender(null);
    });
    const commit = (val) => {
      const m = getSelectedMask();
      if (!m) return;
      const v = Number(val) || 0;
      r.value = String(v);
      n.value = dec ? v.toFixed(dec) : String(Math.round(v));
      m[key] = v;
      renderNow(`Mask ${key}: ${n.value}`);
    };
    r.addEventListener("change", () => commit(r.value));
    n.addEventListener("change", () => commit(n.value));
  });

  $("sel-lut").addEventListener("change", (e) => {
    state.params.lut_name = e.target.value;
    renderNow(`LUT: ${e.target.options[e.target.selectedIndex].text}`);
  });

  $("btn-upload-lut").addEventListener("click", () => $("lut-file-input").click());
  $("lut-file-input").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const form = new FormData();
    form.append("file", f);
    const res = await fetch("/api/luts", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Invalid .cube file" }));
      alert(err.detail);
      return;
    }
    const data = await res.json();
    populateLuts(data.luts, data.id);
    state.params.lut_name = data.id;
    renderNow(`Imported LUT: ${f.name}`);
    e.target.value = "";
  });

  function populateLuts(luts, selectedId = null) {
    const sel = $("sel-lut");
    const prev = selectedId || sel.value || "none";
    sel.innerHTML = "";
    (luts || []).forEach((item) => {
      const opt = document.createElement("option");
      opt.value = item.id;
      opt.textContent = item.label;
      sel.appendChild(opt);
    });
    sel.value = prev;
  }

  function renderFaceInspector() {
    const box = $("face-list");
    if (!state.docId) {
      box.innerHTML = `<div style="padding:8px;color:#666;">Open a photo to detect faces.</div>`;
      return;
    }
    if (!state.faces.length) {
      box.innerHTML = `<div style="padding:8px;color:#666;">No faces detected in this document.</div>`;
      return;
    }
    if (!state.params.face_overrides) state.params.face_overrides = {};
    box.innerHTML = "";
    state.faces.forEach((face) => {
      const ov = state.params.face_overrides[face.id] || {};
      const enabled = ov.enabled !== false;
      const fid = ov.fidelity !== undefined ? Number(ov.fidelity) : Number(state.params.face_fidelity ?? 0.65);

      const row = document.createElement("div");
      row.className = "face-row";
      row.innerHTML = `
        <img src="${face.thumb}" alt="Face ${Number(face.id) + 1}" />
        <div class="face-row-ctrl">
          <label class="wf-check">
            <input type="checkbox" ${enabled ? "checked" : ""} />
            Face #${Number(face.id) + 1} (${Math.round(face.score * 100)}%)
          </label>
          <div class="inline-row">
            <span style="font-size:11px;color:#555;">w:</span>
            <input type="range" class="param-range" min="0" max="1" step="0.05" value="${fid.toFixed(2)}" />
            <span style="font-size:11px;width:28px;text-align:right;">${fid.toFixed(2)}</span>
          </div>
        </div>
      `;
      const chk = row.querySelector("input[type=checkbox]");
      const rng = row.querySelector("input[type=range]");
      const valSpan = row.querySelectorAll("span")[1];

      chk.addEventListener("change", () => {
        state.params.face_overrides[face.id] = { enabled: chk.checked, fidelity: Number(rng.value) };
        renderNow(`Face #${Number(face.id) + 1}: ${chk.checked ? "On" : "Off"}`);
      });
      rng.addEventListener("input", () => {
        valSpan.textContent = Number(rng.value).toFixed(2);
      });
      rng.addEventListener("change", () => {
        state.params.face_overrides[face.id] = { enabled: chk.checked, fidelity: Number(rng.value) };
        renderNow(`Face #${Number(face.id) + 1} Fidelity: ${Number(rng.value).toFixed(2)}`);
      });
      box.appendChild(row);
    });
  }

  function drawHistogram(hist) {
    const canvas = $("histogram-canvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#08080b";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "#1d1d26";
    for (let i = 1; i < 4; i++) {
      const x = Math.round((w * i) / 4) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
    if (!hist) return;
    const plot = (bins, color) => {
      ctx.beginPath(); ctx.moveTo(0, h);
      for (let i = 0; i < 256; i++) ctx.lineTo((i / 255) * w, h - (bins[i] / 100) * (h - 4));
      ctx.lineTo(w, h); ctx.closePath(); ctx.fillStyle = color; ctx.fill();
    };
    ctx.globalCompositeOperation = "screen";
    plot(hist.r, "rgba(235, 77, 92, 0.45)");
    plot(hist.g, "rgba(66, 205, 118, 0.45)");
    plot(hist.b, "rgba(138, 127, 255, 0.58)");
    ctx.globalCompositeOperation = "source-over";
    ctx.beginPath();
    for (let i = 0; i < 256; i++) {
      const x = (i / 255) * w;
      const y = h - (hist.l[i] / 100) * (h - 4);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = "rgba(185, 178, 255, 0.88)";
    ctx.stroke();
    $("hist-telemetry").textContent = `Shd: ${hist.shadow_clip_pct.toFixed(1)}% | Hlt: ${hist.highlight_clip_pct.toFixed(1)}%`;
  }

  function updateClippingOverlay() {
    const c = $("clip-canvas");
    $("tb-clip").classList.toggle("is-checked", state.clipEnabled);
    if (!state.clipEnabled || !state.docId) {
      c.classList.remove("is-visible");
      return;
    }
    const img = $("img-after");
    if (!img.naturalWidth) return;
    c.width = img.naturalWidth;
    c.height = img.naturalHeight;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0);
    const idata = ctx.getImageData(0, 0, c.width, c.height);
    const d = idata.data;
    for (let i = 0; i < d.length; i += 4) {
      const r = d[i], g = d[i + 1], b = d[i + 2];
      if (r >= 253 && g >= 253 && b >= 253) {
        d[i] = 255; d[i + 1] = 20; d[i + 2] = 20; d[i + 3] = 210;
      } else if (r <= 2 && g <= 2 && b <= 2) {
        d[i] = 20; d[i + 1] = 110; d[i + 2] = 255; d[i + 3] = 210;
      } else {
        d[i + 3] = 0;
      }
    }
    ctx.putImageData(idata, 0, 0);
    c.classList.add("is-visible");
  }

  $("img-after").addEventListener("load", () => {
    if (state.clipEnabled) updateClippingOverlay();
  });

  function applyTransform() {
    $("stage-transform").style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
    const pct = `${Math.round(state.zoom * 100)}%`;
    $("st-zoom").textContent = pct;
    if ($("zf-pct")) $("zf-pct").textContent = pct;
  }

  function zoomToFit() {
    if (!state.previewW || !state.previewH) return;
    const host = $("viewport");
    const scale = Math.min((host.clientWidth - 36) / state.previewW, (host.clientHeight - 36) / state.previewH, 3.0);
    state.zoom = Math.max(0.1, scale);
    state.panX = 0;
    state.panY = 0;
    applyTransform();
  }

  function setZoom(z) {
    state.zoom = Math.max(0.1, Math.min(12.0, z));
    applyTransform();
  }

  function updateSplitUI() {
    const before = $("before-layer");
    const line = $("split-line");
    const badge = $("canvas-badge");
    $("tb-split").classList.toggle("is-checked", state.splitEnabled);
    if (state.holdingBefore) {
      before.classList.add("is-visible");
      before.style.clipPath = "inset(0 0 0 0)";
      line.classList.remove("is-visible");
      badge.textContent = "ORIGINAL (BEFORE)";
      badge.classList.add("is-visible");
    } else if (state.splitEnabled) {
      before.classList.add("is-visible");
      before.style.clipPath = `inset(0 ${100 - state.splitPct}% 0 0)`;
      line.classList.add("is-visible");
      line.style.left = `${state.splitPct}%`;
      badge.textContent = "SPLIT COMPARE (LEFT: BEFORE | RIGHT: AFTER)";
      badge.classList.add("is-visible");
    } else if (state.eyedropperMode) {
      before.classList.remove("is-visible");
      line.classList.remove("is-visible");
      badge.textContent = "WHITE BALANCE EYEDROPPER - CLICK A NEUTRAL GRAY/WHITE AREA";
      badge.classList.add("is-visible");
    } else {
      before.classList.remove("is-visible");
      line.classList.remove("is-visible");
      badge.classList.remove("is-visible");
    }
  }

  function updateCropBoxUI() {
    const r = state.cropRect;
    const box = $("crop-box");
    box.style.left = `${r.x * 100}%`;
    box.style.top = `${r.y * 100}%`;
    box.style.width = `${r.w * 100}%`;
    box.style.height = `${r.h * 100}%`;
  }

  function setCropMode(active) {
    if (!state.docId) return;
    state.cropMode = active;
    if (active) { setEyedropperMode(false); setHealingMode(false); }
    $("tb-crop").classList.toggle("is-checked", active);
    $("crop-overlay").classList.toggle("is-visible", active);
    $("crop-bar").classList.toggle("is-visible", active);
    if (active) {
      state.cropRect = { x: 0.08, y: 0.08, w: 0.84, h: 0.84 };
      updateCropBoxUI();
    }
  }

  function setEyedropperMode(active) {
    if (!state.docId) return;
    state.eyedropperMode = active;
    if (active) { setCropMode(false); setHealingMode(false); }
    $("tb-wb").classList.toggle("is-checked", active);
    $("viewport").classList.toggle("is-eyedropper", active);
    updateSplitUI();
  }

  function setHealingMode(active) {
    if (!state.docId) return;
    state.healingMode = active;
    if (active) { setCropMode(false); setEyedropperMode(false); }
    $("tb-heal").classList.toggle("is-checked", active);
    $("viewport").classList.toggle("is-healing", active);
    const badge = $("canvas-badge");
    if (active) {
      badge.textContent = `SPOT HEALING BRUSH (RADIUS ${$("heal-size").value}px) - CLICK BLEMISH TO HEAL`;
      badge.classList.add("is-visible");
    } else {
      updateSplitUI();
    }
  }

  async function refreshMaskOverlay() {
    const img = $("mask-overlay-img");
    $("tb-mask-ov").classList.toggle("is-checked", state.maskOverlayEnabled);
    if (!state.maskOverlayEnabled || !state.docId) {
      img.classList.remove("is-visible");
      return;
    }
    const res = await fetch(`/api/documents/${state.docId}/mask-overlay`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ params: state.params, preview: true, mask_index: state.selectedMaskIdx }),
    });
    if (res.ok) {
      const data = await res.json();
      img.src = data.overlay_data;
      img.classList.add("is-visible");
    }
  }

  function setTwoUpMode(active) {
    if (!state.docId) return;
    state.twoUpEnabled = active;
    $("tb-twoup").classList.toggle("is-checked", active);
    $("viewport").classList.toggle("is-visible", !active);
    $("two-up-view").classList.toggle("is-visible", active);
    if (active) {
      $("img-twoup-before").src = $("img-before").src;
      $("img-twoup-after").src = $("img-after").src;
    }
  }

  let draggingPan = false, draggingSplit = false, cropDrag = null;
  let panStartX = 0, panStartY = 0;

  $("split-line").addEventListener("mousedown", (e) => { e.stopPropagation(); draggingSplit = true; });
  $("crop-box").addEventListener("mousedown", (e) => {
    if (!state.cropMode) return;
    e.stopPropagation();
    const handle = e.target.dataset.handle || "move";
    cropDrag = { handle, startX: e.clientX, startY: e.clientY, startRect: { ...state.cropRect } };
  });

  $("viewport").addEventListener("mousedown", async (e) => {
    if (e.button !== 0 || draggingSplit || cropDrag) return;
    if (state.healingMode) {
      const rect = $("stage-transform").getBoundingClientRect();
      const x = (e.clientX - rect.left) / Math.max(1, rect.width);
      const y = (e.clientY - rect.top) / Math.max(1, rect.height);
      if (x >= 0 && x <= 1 && y >= 0 && y <= 1) {
        if (!Array.isArray(state.params.healing_spots)) state.params.healing_spots = [];
        const pxR = Number($("heal-size").value) || 16;
        const normR = Math.max(0.005, Math.min(0.08, pxR / Math.max(1, Math.min(state.previewW, state.previewH))));
        state.params.healing_spots.push({ x, y, r: normR });
        renderNow(`Spot Heal (#${state.params.healing_spots.length})`);
      }
      return;
    }
    if (state.eyedropperMode) {
      const rect = $("stage-transform").getBoundingClientRect();
      const x = (e.clientX - rect.left) / Math.max(1, rect.width);
      const y = (e.clientY - rect.top) / Math.max(1, rect.height);
      if (x >= 0 && x <= 1 && y >= 0 && y <= 1) {
        setEyedropperMode(false);
        $("render-indicator").classList.add("is-visible");
        try {
          const res = await fetch(`/api/documents/${state.docId}/wb-sample`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ x, y, params: state.params }),
          });
          if (res.ok) applyRenderPayload(await res.json());
        } finally {
          $("render-indicator").classList.remove("is-visible");
        }
      }
      return;
    }
    draggingPan = true;
    panStartX = e.clientX - state.panX;
    panStartY = e.clientY - state.panY;
    $("viewport").classList.add("is-panning");
  });

  window.addEventListener("mousemove", (e) => {
    if (cropDrag) {
      const rect = $("stage-transform").getBoundingClientRect();
      const dx = (e.clientX - cropDrag.startX) / Math.max(1, rect.width);
      const dy = (e.clientY - cropDrag.startY) / Math.max(1, rect.height);
      const r = { ...cropDrag.startRect };
      if (cropDrag.handle === "move") {
        r.x = Math.max(0, Math.min(1 - r.w, r.x + dx));
        r.y = Math.max(0, Math.min(1 - r.h, r.y + dy));
      } else {
        if (cropDrag.handle.includes("e")) r.w = Math.max(0.08, Math.min(1 - r.x, r.w + dx));
        if (cropDrag.handle.includes("s")) r.h = Math.max(0.08, Math.min(1 - r.y, r.h + dy));
        if (cropDrag.handle.includes("w")) {
          const nx = Math.max(0, Math.min(r.x + r.w - 0.08, r.x + dx));
          r.w += r.x - nx; r.x = nx;
        }
        if (cropDrag.handle.includes("n")) {
          const ny = Math.max(0, Math.min(r.y + r.h - 0.08, r.y + dy));
          r.h += r.y - ny; r.y = ny;
        }
        const asp = $("crop-aspect").value;
        if (asp !== "free" && state.previewW && state.previewH) {
          const [aw, ah] = asp.split(":").map(Number);
          const targetRatio = (aw / ah) * (state.previewH / state.previewW);
          r.h = Math.min(1 - r.y, Math.max(0.08, r.w / targetRatio));
        }
      }
      state.cropRect = r;
      updateCropBoxUI();
      return;
    }
    if (draggingSplit) {
      const rect = $("stage-transform").getBoundingClientRect();
      state.splitPct = Math.max(0, Math.min(100, ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100));
      updateSplitUI();
      return;
    }
    if (draggingPan) {
      state.panX = e.clientX - panStartX;
      state.panY = e.clientY - panStartY;
      applyTransform();
    }
  });

  window.addEventListener("mouseup", () => {
    draggingPan = false;
    draggingSplit = false;
    cropDrag = null;
    $("viewport").classList.remove("is-panning");
  });

  const sampleCanvas = document.createElement("canvas");
  const sampleCtx = sampleCanvas.getContext("2d", { willReadFrequently: true });
  $("img-after").addEventListener("load", () => {
    const img = $("img-after");
    if (img.naturalWidth) {
      sampleCanvas.width = img.naturalWidth;
      sampleCanvas.height = img.naturalHeight;
      sampleCtx.drawImage(img, 0, 0);
    }
    if (state.twoUpEnabled) $("img-twoup-after").src = img.src;
  });

  $("viewport").addEventListener("mousemove", (e) => {
    if (!state.docId || !sampleCanvas.width) return;
    const rect = $("stage-transform").getBoundingClientRect();
    const nx = (e.clientX - rect.left) / Math.max(1, rect.width);
    const ny = (e.clientY - rect.top) / Math.max(1, rect.height);
    if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return;

    const px = Math.min(sampleCanvas.width - 1, Math.max(0, Math.floor(nx * sampleCanvas.width)));
    const py = Math.min(sampleCanvas.height - 1, Math.max(0, Math.floor(ny * sampleCanvas.height)));
    const pixel = sampleCtx.getImageData(px, py, 1, 1).data;
    $("st-rgb").textContent = `${px},${py} | R:${pixel[0]} G:${pixel[1]} B:${pixel[2]}`;

    const lc = $("loupe-canvas");
    if (lc && lc.offsetParent !== null) {
      const lctx = lc.getContext("2d");
      const srcW = Math.round(lc.width / 2);
      const srcH = Math.round(lc.height / 2);
      lctx.fillStyle = "#1b1b1b";
      lctx.fillRect(0, 0, lc.width, lc.height);
      lctx.drawImage(sampleCanvas, px - srcW / 2, py - srcH / 2, srcW, srcH, 0, 0, lc.width, lc.height);
      lctx.strokeStyle = "rgba(255,255,255,0.6)";
      lctx.beginPath();
      lctx.moveTo(lc.width / 2 - 6, lc.height / 2); lctx.lineTo(lc.width / 2 + 6, lc.height / 2);
      lctx.moveTo(lc.width / 2, lc.height / 2 - 6); lctx.lineTo(lc.width / 2, lc.height / 2 + 6);
      lctx.stroke();
    }
  });

  $("viewport").addEventListener("wheel", (e) => {
    if (!state.docId) return;
    e.preventDefault();
    let dy = e.deltaY;
    if (e.deltaMode === 1) dy *= 16;
    else if (e.deltaMode === 2) dy *= 120;
    const clamped = Math.max(-120, Math.min(120, dy));
    const sens = e.ctrlKey ? 0.008 : 0.0032;
    const prevZoom = state.zoom;
    const nextZoom = Math.max(0.1, Math.min(12.0, prevZoom * Math.exp(-clamped * sens)));
    const rect = $("viewport").getBoundingClientRect();
    const cx = e.clientX - rect.left - rect.width / 2;
    const cy = e.clientY - rect.top - rect.height / 2;
    const ratio = nextZoom / prevZoom;
    state.panX = cx - (cx - state.panX) * ratio;
    state.panY = cy - (cy - state.panY) * ratio;
    state.zoom = nextZoom;
    applyTransform();
  }, { passive: false });

  $("viewport").addEventListener("dblclick", (e) => {
    if (!state.docId || e.target.closest("#split-line")) return;
    if (state.zoom > 1.8) zoomToFit();
    else setZoom(Math.max(2.0, state.zoom * 2.0));
  });

  $("btn-crop-apply").addEventListener("click", () => {
    const r = state.cropRect;
    const curX = state.params.crop_x || 0;
    const curY = state.params.crop_y || 0;
    const curW = state.params.crop_w || 1;
    const curH = state.params.crop_h || 1;
    state.params.crop_x = curX + r.x * curW;
    state.params.crop_y = curY + r.y * curH;
    state.params.crop_w = r.w * curW;
    state.params.crop_h = r.h * curH;
    setCropMode(false);
    renderNow("Crop Applied");
  });
  $("btn-crop-reset").addEventListener("click", () => {
    state.params.crop_x = 0; state.params.crop_y = 0; state.params.crop_w = 1; state.params.crop_h = 1;
    setCropMode(false);
    renderNow("Reset Crop");
  });
  $("btn-crop-cancel").addEventListener("click", () => setCropMode(false));

  function setDocControlsEnabled(enabled) {
    [
      "tb-export", "tb-auto-dev", "btn-left-enhance", "tb-remove-bg", "btn-left-remove-bg", "tb-reset", "tb-crop", "tb-wb", "tb-heal", "heal-size",
      "tb-rot-ccw", "tb-rot-cw", "tb-flip-h", "tb-zoom-out", "tb-zoom-fit",
      "tb-zoom-100", "tb-zoom-in", "tb-split", "tb-twoup", "tb-before", "tb-clip", "tb-mask-ov",
      "preset-select", "mi-export", "mi-proj-save", "mi-proj-load", "mi-copy-settings",
      "mi-auto-dev", "mi-reset", "mi-crop", "mi-wb-dropper", "mi-heal", "mi-heal-clear",
      "mi-rot-cw", "mi-rot-ccw", "mi-flip-h", "mi-flip-v", "mi-zoom-fit", "mi-zoom-100",
      "mi-split", "mi-twoup", "mi-clip", "mi-mask-ov",
    ].forEach((id) => {
      const el = $(id);
      if (el) el.disabled = !enabled;
    });
  }

  function updateHistoryUI(history) {
    if (!history) return;
    $("tb-undo").disabled = !history.can_undo;
    $("tb-redo").disabled = !history.can_redo;
    $("mi-undo").disabled = !history.can_undo;
    $("mi-redo").disabled = !history.can_redo;

    ["history-list", "left-history-list"].forEach((listId) => {
      const list = $(listId);
      if (!list) return;
      list.innerHTML = "";
      history.entries.forEach((entry) => {
        const div = document.createElement("div");
        div.className = "history-item";
        if (entry.active) div.classList.add("is-active");
        else if (entry.index > history.index) div.classList.add("is-future");
        div.textContent = `${entry.index + 1}. ${entry.label}`;
        div.addEventListener("click", () => doHistoryAction(`/api/documents/${state.docId}/history/${entry.index}`));
        list.appendChild(div);
      });
    });
  }

  function renderMetadataTable(meta) {
    const tbody = $("meta-table").querySelector("tbody");
    tbody.innerHTML = "";
    const entries = Object.entries(meta || {});
    if (!entries.length) {
      tbody.innerHTML = `<tr><td colspan="2" style="color:#666;">No EXIF metadata available.</td></tr>`;
      return;
    }
    entries.forEach(([k, v]) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${k}</td><td>${v}</td>`;
      tbody.appendChild(tr);
    });
  }

  function renderSnapshotsUI(snapshots) {
    state.snapshots = snapshots || [];
    const box = $("snapshot-list");
    if (!state.snapshots.length) {
      box.innerHTML = `<div style="padding:6px;color:#666;">No snapshots saved yet.</div>`;
      return;
    }
    box.innerHTML = "";
    state.snapshots.forEach((s) => {
      const row = document.createElement("div");
      row.className = "layer-item";
      row.innerHTML = `
        <span class="layer-item-left">${s.name}</span>
        <div class="layer-item-btns">
          <button type="button" class="mini-btn" data-act="a">Set A</button>
          <button type="button" class="mini-btn" data-act="load">Load</button>
          <button type="button" class="mini-btn" data-act="del">X</button>
        </div>
      `;
      row.querySelector('[data-act="a"]').addEventListener("click", async () => {
        const res = await fetch(`/api/documents/${state.docId}/snapshots/${s.id}/image`);
        if (!res.ok) return;
        const data = await res.json();
        $("img-before").src = data.image_data;
        $("img-twoup-before").src = data.image_data;
        state.compareALabel = `A: ${s.name}`;
        state.splitEnabled = true;
        updateSplitUI();
      });
      row.querySelector('[data-act="load"]').addEventListener("click", () => {
        doHistoryAction(`/api/documents/${state.docId}/snapshots/${s.id}/restore`);
      });
      row.querySelector('[data-act="del"]').addEventListener("click", async () => {
        const res = await fetch(`/api/documents/${state.docId}/snapshots/${s.id}`, { method: "DELETE" });
        if (res.ok) renderSnapshotsUI((await res.json()).snapshots);
      });
      box.appendChild(row);
    });
  }

  function renderFilmstripUI(items) {
    const bar = $("filmstrip");
    const box = $("filmstrip-items");
    if (!items || !items.length) {
      bar.classList.remove("is-visible");
      return;
    }
    bar.classList.add("is-visible");
    box.innerHTML = "";
    items.forEach((item) => {
      const card = document.createElement("div");
      card.className = "film-thumb" + (item.doc_id === state.docId ? " is-active" : "");
      card.title = `${item.filename} (${item.width}x${item.height})`;
      card.innerHTML = `<img src="${item.thumb}" alt="${item.filename}" /><span>${item.filename}</span>`;
      card.addEventListener("click", () => switchDocument(item.doc_id));
      box.appendChild(card);
    });
  }

  async function switchDocument(docId) {
    if (!docId || docId === state.docId) return;
    $("render-indicator").classList.add("is-visible");
    try {
      const res = await fetch(`/api/documents/${docId}`);
      if (!res.ok) return;
      const data = await res.json();
      hydrateOpenDocument(data);
    } finally {
      $("render-indicator").classList.remove("is-visible");
    }
  }

  function hydrateOpenDocument(data) {
    state.docId = data.doc_id;
    state.filename = data.filename;
    state.fullW = data.full_width;
    state.fullH = data.full_height;
    const sizeChanged = (data.width && data.width !== state.previewW) || (data.height && data.height !== state.previewH);
    state.previewW = data.width;
    state.previewH = data.height;
    if (sizeChanged) requestAnimationFrame(zoomToFit);
    state.faces = data.faces || [];
    state.compareALabel = "ORIGINAL";

    $("img-before").src = data.original_url;
    $("img-twoup-before").src = data.original_url;
    $("img-after").src = data.image_data;
    $("img-twoup-after").src = data.image_data;
    $("empty-dialog").style.display = "none";
    if (!state.twoUpEnabled) $("viewport").classList.add("is-visible");
    setDocControlsEnabled(true);
    syncUIFromParams(data.params);
    drawHistogram(data.histogram);
    updateHistoryUI(data.history);
    renderMetadataTable(data.metadata);
    renderSnapshotsUI(data.snapshots || []);
    if (data.filmstrip) renderFilmstripUI(data.filmstrip);

    $("st-doc").textContent = data.filename;
    if ($("menu-doc-title")) $("menu-doc-title").textContent = data.filename;
    $("st-dims").textContent = `${data.full_width} x ${data.full_height} px`;
    $("st-face").textContent = `Face AI: ${state.faces.length} detected`;
    $("st-time").textContent = "0 ms";
    document.querySelectorAll("#left-preset-list .preset-pill").forEach((b) => { b.disabled = false; });
    requestAnimationFrame(zoomToFit);
  }

  function applyRenderPayload(data) {
    $("img-after").src = data.image_data;
    drawHistogram(data.histogram);
    $("st-time").textContent = `${data.elapsed_ms ?? 0} ms`;
    if (data.interactive) return;

    const sizeChanged = (data.width && data.width !== state.previewW) || (data.height && data.height !== state.previewH);
    state.previewW = data.width;
    state.previewH = data.height;
    if (sizeChanged) requestAnimationFrame(zoomToFit);
    if (data.params) syncUIFromParams(data.params);
    if (data.history) updateHistoryUI(data.history);
    if (data.snapshots) renderSnapshotsUI(data.snapshots);
    $("st-doc").textContent = data.filename;
    $("st-dims").textContent = `${data.full_width} x ${data.full_height} px`;
    $("st-face").textContent =
      data.face_engine && data.face_engine !== "off"
        ? `Face AI: ${data.face_engine} (${data.faces_restored})`
        : "Face AI: off";
    if (state.maskOverlayEnabled) refreshMaskOverlay();
  }

  async function openDocumentForm(formData, autoPreset = null) {
    $("render-indicator").classList.add("is-visible");
    try {
      const res = await fetch("/api/documents", { method: "POST", body: formData });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Failed to open document");
      }
      const data = await res.json();
      hydrateOpenDocument(data);
      $("preset-select").value = "";
      if (autoPreset && state.presets[autoPreset]) applyPresetKey(autoPreset);
    } catch (err) {
      alert(err.message);
    } finally {
      $("render-indicator").classList.remove("is-visible");
    }
  }

  function scheduleRender(commitLabel = null) {
    if (!state.docId) return;
    if (commitLabel) {
      renderNow(commitLabel, false);
      return;
    }
    if (state.renderInFlight) {
      state.renderQueued = true;
      return;
    }
    if (!state.renderTimer) {
      state.renderTimer = requestAnimationFrame(() => {
        state.renderTimer = null;
        renderNow(null, true);
      });
    }
  }

  async function renderNow(commitLabel = null, interactive = false) {
    if (!state.docId) return;
    if (state.renderTimer) {
      cancelAnimationFrame(state.renderTimer);
      state.renderTimer = null;
    }
    if (interactive && state.renderInFlight) {
      state.renderQueued = true;
      return;
    }
    if (!interactive && state.renderInFlight) {
      if (state.renderInFlightInteractive && state.renderAbort) {
        try { state.renderAbort.abort(); } catch (_) {}
      } else {
        state.renderQueued = true;
        state.queuedCommitLabel = commitLabel;
        return;
      }
    }

    state.renderAbort = new AbortController();
    state.renderInFlight = true;
    state.renderInFlightInteractive = interactive;
    const seq = ++state.renderSeq;
    if (!interactive) $("render-indicator").classList.add("is-visible");
    try {
      const res = await fetch(`/api/documents/${state.docId}/render`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state.renderAbort.signal,
        body: JSON.stringify({
          params: state.params,
          commit_label: commitLabel,
          preview: true,
          interactive: interactive,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Render failed");
      }
      const data = await res.json();
      if (seq === state.renderSeq) applyRenderPayload(data);
    } catch (err) {
      if (err.name !== "AbortError") $("st-doc").textContent = `Error: ${err.message}`;
    } finally {
      if (seq === state.renderSeq) {
        state.renderInFlight = false;
        state.renderInFlightInteractive = false;
        $("render-indicator").classList.remove("is-visible");
        if (state.renderQueued) {
          const nextCommit = state.queuedCommitLabel;
          state.renderQueued = false;
          state.queuedCommitLabel = null;
          renderNow(nextCommit, !nextCommit);
        }
      }
    }
  }

  async function doHistoryAction(url) {
    if (!state.docId) return;
    $("render-indicator").classList.add("is-visible");
    try {
      const res = await fetch(url, { method: "POST" });
      if (res.ok) applyRenderPayload(await res.json());
    } finally {
      $("render-indicator").classList.remove("is-visible");
    }
  }

  function populatePresets(presets) {
    state.presets = presets || {};
    const sel = $("preset-select");
    const cur = sel.value;
    sel.innerHTML = `<option value="">-- Select Preset --</option>`;
    const leftList = $("left-preset-list");
    if (leftList) leftList.innerHTML = "";
    Object.entries(state.presets).forEach(([key, item]) => {
      const label = item.builtin === false ? `[User] ${item.label}` : item.label;
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = label;
      sel.appendChild(opt);
      if (leftList) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "preset-pill" + (cur === key ? " is-active" : "");
        btn.dataset.presetKey = key;
        btn.textContent = label;
        btn.disabled = !state.docId;
        btn.addEventListener("click", () => applyPresetKey(key));
        leftList.appendChild(btn);
      }
    });
    if (cur && state.presets[cur]) sel.value = cur;
    $("btn-del-preset").disabled = !(sel.value && state.presets[sel.value]?.builtin === false);
  }

  function applyPresetKey(key) {
    const preset = state.presets[key];
    if (!preset || !state.docId) return;
    $("preset-select").value = key;
    document.querySelectorAll("#left-preset-list .preset-pill").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.presetKey === key);
    });
    $("btn-del-preset").disabled = preset.builtin !== false;
    const geom = {
      rotate_90: state.params.rotate_90 || 0,
      flip_h: Boolean(state.params.flip_h),
      flip_v: Boolean(state.params.flip_v),
      straighten: state.params.straighten || 0,
      crop_x: state.params.crop_x || 0,
      crop_y: state.params.crop_y || 0,
      crop_w: state.params.crop_w || 1,
      crop_h: state.params.crop_h || 1,
    };
    const merged = key === "neutral" ? { ...preset.params } : { ...preset.params, ...geom };
    syncUIFromParams(merged);
    renderNow(`Preset: ${preset.label}`);
  }

  $("btn-save-preset").addEventListener("click", async () => {
    const name = $("inp-preset-name").value.trim();
    if (!name) return alert("Enter a preset name first.");
    const res = await fetch("/api/presets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, params: state.params }),
    });
    if (res.ok) {
      const data = await res.json();
      populatePresets(data.presets);
      $("preset-select").value = data.key;
      $("btn-del-preset").disabled = false;
      $("inp-preset-name").value = "";
    }
  });

  $("btn-del-preset").addEventListener("click", async () => {
    const key = $("preset-select").value;
    if (!key || !key.startsWith("user_")) return;
    const res = await fetch(`/api/presets/${key}`, { method: "DELETE" });
    if (res.ok) {
      const data = await res.json();
      populatePresets(data.presets);
    }
  });

  let pendingAutoEnhance = false;
  const triggerOpen = () => { pendingAutoEnhance = false; $("file-input").click(); };
  const triggerOpenAndEnhance = () => { pendingAutoEnhance = true; $("file-input").click(); };
  $("tb-open").addEventListener("click", triggerOpen);
  $("mi-open").addEventListener("click", triggerOpen);
  $("btn-empty-open").addEventListener("click", triggerOpen);
  if ($("btn-empty-enhance")) $("btn-empty-enhance").addEventListener("click", triggerOpenAndEnhance);

  $("file-input").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const autoEnhance = pendingAutoEnhance;
    pendingAutoEnhance = false;
    const form = new FormData(); form.append("file", f);
    await openDocumentForm(form);
    if (autoEnhance && state.docId) await doAutoDev();
    e.target.value = "";
  });

  $("canvas-host").addEventListener("dragover", (e) => e.preventDefault());
  $("canvas-host").addEventListener("drop", (e) => {
    e.preventDefault();
    const f = e.dataTransfer.files[0];
    if (!f) return;
    const form = new FormData(); form.append("file", f);
    openDocumentForm(form);
  });

  const doUndo = () => doHistoryAction(`/api/documents/${state.docId}/undo`);
  const doRedo = () => doHistoryAction(`/api/documents/${state.docId}/redo`);
  const doReset = () => applyPresetKey("neutral");
  const doAutoDev = async () => {
    if (!state.docId) return;
    const ind = $("render-indicator");
    const prevText = ind.textContent;
    ind.textContent = "Enhancing with AI (RTX GPU)...";
    ind.classList.add("is-visible");
    try {
      const res = await fetch(`/api/documents/${state.docId}/auto-develop`, { method: "POST" });
      if (res.ok) {
        applyRenderPayload(await res.json());
        if (!state.twoUpEnabled && !state.splitEnabled) {
          state.splitEnabled = true;
          state.splitPct = 50;
          updateSplitUI();
        }
      }
    } finally {
      ind.textContent = prevText || "Rendering...";
      ind.classList.remove("is-visible");
    }
  };

  $("tb-undo").addEventListener("click", doUndo);
  $("mi-undo").addEventListener("click", doUndo);
  $("tb-redo").addEventListener("click", doRedo);
  $("mi-redo").addEventListener("click", doRedo);
  $("tb-reset").addEventListener("click", doReset);
  $("mi-reset").addEventListener("click", doReset);
  $("tb-auto-dev").addEventListener("click", doAutoDev);
  if ($("btn-left-enhance")) $("btn-left-enhance").addEventListener("click", doAutoDev);
  $("mi-auto-dev").addEventListener("click", doAutoDev);

  const toggleRemoveBg = () => {
    if (!state.docId) return;
    const next = (state.params.remove_bg || "off") === "off" ? "transparent" : "off";
    state.params.remove_bg = next;
    if ($("sel-remove-bg")) $("sel-remove-bg").value = next;
    if ($("tb-remove-bg")) $("tb-remove-bg").classList.toggle("is-checked", next !== "off");
    renderNow(next === "off" ? "Restore Background" : "Remove Background (AI)");
  };
  if ($("tb-remove-bg")) $("tb-remove-bg").addEventListener("click", toggleRemoveBg);
  if ($("btn-left-remove-bg")) $("btn-left-remove-bg").addEventListener("click", toggleRemoveBg);
  if ($("sel-remove-bg")) {
    $("sel-remove-bg").addEventListener("change", (e) => {
      state.params.remove_bg = e.target.value;
      if ($("tb-remove-bg")) $("tb-remove-bg").classList.toggle("is-checked", e.target.value !== "off");
      renderNow(`Background: ${e.target.value}`);
    });
  }

  async function quickExportFormat(fmt) {
    if (!state.docId) return;
    const ind = $("render-indicator");
    const prevText = ind.textContent;
    ind.textContent = `Saving ${fmt.toUpperCase()}...`;
    ind.classList.add("is-visible");
    try {
      const res = await fetch(`/api/documents/${state.docId}/export`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          params: state.params,
          format: fmt,
          quality: 95,
          save_history: false,
          resize_preset: "original",
          watermark_type: "none",
        }),
      });
      if (!res.ok) throw new Error("Export failed");
      const savedPath = res.headers.get("X-Saved-Path") || "";
      await res.blob();
      if (savedPath) {
        $("st-doc").textContent = `Saved: ${savedPath}`;
      }
    } catch (err) {
      alert(err.message);
    } finally {
      ind.textContent = prevText || "Rendering...";
      ind.classList.remove("is-visible");
    }
  }

  if ($("sel-lens-profile")) {
    $("sel-lens-profile").addEventListener("change", (e) => {
      state.params.lens_profile = e.target.value;
      renderNow(`Lens Profile: ${e.target.options[e.target.selectedIndex].text}`);
    });
    fetch("/api/lens-profiles").then((r) => r.json()).then((d) => {
      const sel = $("sel-lens-profile");
      if (!sel || !d.profiles) return;
      sel.innerHTML = "";
      Object.entries(d.profiles).forEach(([k, label]) => {
        const opt = document.createElement("option");
        opt.value = k;
        opt.textContent = label;
        sel.appendChild(opt);
      });
      sel.value = state.params.lens_profile || "off";
    }).catch(() => {});
  }

  const ctxMenu = $("canvas-ctx-menu");
  const closeCtxMenu = () => { if (ctxMenu) ctxMenu.classList.remove("is-open"); };
  if (ctxMenu) {
    $("canvas-host").addEventListener("contextmenu", (e) => {
      if (!state.docId) return;
      e.preventDefault();
      ctxMenu.classList.add("is-open");
      const mw = ctxMenu.offsetWidth || 250;
      const mh = ctxMenu.offsetHeight || 340;
      const x = Math.min(e.clientX, window.innerWidth - mw - 8);
      const y = Math.min(e.clientY, window.innerHeight - mh - 8);
      ctxMenu.style.left = `${Math.max(6, x)}px`;
      ctxMenu.style.top = `${Math.max(6, y)}px`;
    });
    document.addEventListener("click", closeCtxMenu);
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeCtxMenu(); });
    ctxMenu.querySelectorAll("[data-ctx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const act = btn.dataset.ctx;
        closeCtxMenu();
        if (act === "save-png") quickExportFormat("png");
        else if (act === "save-jpeg") quickExportFormat("jpeg");
        else if (act === "save-webp") quickExportFormat("webp");
        else if (act === "save-tiff") quickExportFormat("tiff");
        else if (act === "export-dialog") $("export-modal").classList.add("is-open");
        else if (act === "ai-enhance") doAutoDev();
        else if (act === "toggle-bg") toggleRemoveBg();
        else if (act === "toggle-split") { state.splitEnabled = !state.splitEnabled; updateSplitUI(); }
        else if (act === "zoom-fit") zoomToFit();
        else if (act === "zoom-100") zoom100();
        else if (act === "copy-settings") {
          state.copiedParams = JSON.parse(JSON.stringify(state.params));
          $("mi-paste-settings").disabled = false;
          $("btn-film-paste").disabled = false;
        }
        else if (act === "reset-all") doReset();
      });
    });
  }

  $("tb-crop").addEventListener("click", () => setCropMode(!state.cropMode));
  $("mi-crop").addEventListener("click", () => setCropMode(!state.cropMode));
  $("tb-wb").addEventListener("click", () => setEyedropperMode(!state.eyedropperMode));
  $("mi-wb-dropper").addEventListener("click", () => setEyedropperMode(!state.eyedropperMode));
  $("tb-heal").addEventListener("click", () => setHealingMode(!state.healingMode));
  $("mi-heal").addEventListener("click", () => setHealingMode(!state.healingMode));
  $("mi-heal-clear").addEventListener("click", () => {
    if (!state.docId) return;
    state.params.healing_spots = [];
    renderNow("Cleared Healing Spots");
  });

  $("mi-proj-save").addEventListener("click", async () => {
    if (!state.docId) return;
    const res = await fetch(`/api/documents/${state.docId}/project/save`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ params: state.params }),
    });
    if (!res.ok) return;
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${state.filename.replace(/\.[^.]+$/, "") || "project"}.oblique`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  });
  $("mi-proj-load").addEventListener("click", () => $("project-file-input").click());
  $("project-file-input").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f || !state.docId) return;
    const form = new FormData(); form.append("file", f);
    const res = await fetch(`/api/documents/${state.docId}/project/load`, { method: "POST", body: form });
    if (res.ok) applyRenderPayload(await res.json());
    else alert("Invalid .oblique project file.");
    e.target.value = "";
  });

  $("btn-save-snap").addEventListener("click", async () => {
    if (!state.docId) return;
    const name = $("inp-snap-name").value.trim();
    const res = await fetch(`/api/documents/${state.docId}/snapshots`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, params: state.params }),
    });
    if (res.ok) {
      renderSnapshotsUI((await res.json()).snapshots);
      $("inp-snap-name").value = "";
    }
  });
  $("btn-reset-ab").addEventListener("click", () => {
    if (!state.docId) return;
    const orig = `/api/documents/${state.docId}/original`;
    $("img-before").src = orig;
    $("img-twoup-before").src = orig;
    state.compareALabel = "ORIGINAL";
    updateSplitUI();
  });

  const copySettings = () => {
    if (!state.docId) return;
    const clone = JSON.parse(JSON.stringify(state.params));
    delete clone.crop_x; delete clone.crop_y; delete clone.crop_w; delete clone.crop_h;
    delete clone.rotate_90; delete clone.flip_h; delete clone.flip_v; delete clone.healing_spots;
    state.copiedParams = clone;
    $("btn-film-paste").disabled = false;
    $("mi-paste-settings").disabled = false;
    $("st-doc").textContent = `${state.filename} - Edit settings copied`;
  };
  const pasteSettings = () => {
    if (!state.docId || !state.copiedParams) return;
    const merged = { ...state.params, ...JSON.parse(JSON.stringify(state.copiedParams)) };
    syncUIFromParams(merged);
    renderNow("Pasted Edit Settings");
  };
  $("btn-film-copy").addEventListener("click", copySettings);
  $("mi-copy-settings").addEventListener("click", copySettings);
  $("btn-film-paste").addEventListener("click", pasteSettings);
  $("mi-paste-settings").addEventListener("click", pasteSettings);

  const openShortcuts = () => $("shortcuts-modal").classList.add("is-open");
  const closeShortcuts = () => $("shortcuts-modal").classList.remove("is-open");
  $("mi-shortcuts").addEventListener("click", openShortcuts);
  $("btn-shortcuts-x").addEventListener("click", closeShortcuts);
  $("btn-shortcuts-ok").addEventListener("click", closeShortcuts);

  const rotateBy = (deg, label) => {
    if (!state.docId) return;
    state.params.rotate_90 = ((state.params.rotate_90 || 0) + deg + 360) % 360;
    renderNow(label);
  };
  const flipAxis = (axis, label) => {
    if (!state.docId) return;
    state.params[axis] = !state.params[axis];
    renderNow(label);
  };

  $("tb-rot-cw").addEventListener("click", () => rotateBy(90, "Rotate 90 CW"));
  $("mi-rot-cw").addEventListener("click", () => rotateBy(90, "Rotate 90 CW"));
  $("tb-rot-ccw").addEventListener("click", () => rotateBy(-90, "Rotate 90 CCW"));
  $("mi-rot-ccw").addEventListener("click", () => rotateBy(-90, "Rotate 90 CCW"));
  $("tb-flip-h").addEventListener("click", () => flipAxis("flip_h", "Flip Horizontal"));
  $("mi-flip-h").addEventListener("click", () => flipAxis("flip_h", "Flip Horizontal"));
  $("mi-flip-v").addEventListener("click", () => flipAxis("flip_v", "Flip Vertical"));

  $("tb-zoom-in").addEventListener("click", () => setZoom(state.zoom * 1.25));
  $("tb-zoom-out").addEventListener("click", () => setZoom(state.zoom / 1.25));
  $("tb-zoom-fit").addEventListener("click", zoomToFit);
  $("mi-zoom-fit").addEventListener("click", zoomToFit);
  const zoom100 = () => { state.panX = 0; state.panY = 0; setZoom(1.0); };
  $("tb-zoom-100").addEventListener("click", zoom100);
  $("mi-zoom-100").addEventListener("click", zoom100);
  if ($("zf-in")) $("zf-in").addEventListener("click", () => setZoom(state.zoom * 1.25));
  if ($("zf-out")) $("zf-out").addEventListener("click", () => setZoom(state.zoom / 1.25));
  if ($("zf-fit")) $("zf-fit").addEventListener("click", zoomToFit);
  if ($("zf-pct")) $("zf-pct").addEventListener("click", zoom100);

  const toggleSplit = () => { if (!state.docId) return; state.splitEnabled = !state.splitEnabled; updateSplitUI(); };
  $("tb-split").addEventListener("click", toggleSplit);
  $("mi-split").addEventListener("click", toggleSplit);

  const toggleTwoUp = () => { if (!state.docId) return; setTwoUpMode(!state.twoUpEnabled); };
  $("tb-twoup").addEventListener("click", toggleTwoUp);
  $("mi-twoup").addEventListener("click", toggleTwoUp);

  const toggleClip = () => { if (!state.docId) return; state.clipEnabled = !state.clipEnabled; updateClippingOverlay(); };
  $("tb-clip").addEventListener("click", toggleClip);
  $("mi-clip").addEventListener("click", toggleClip);

  const toggleMaskOverlay = () => { if (!state.docId) return; state.maskOverlayEnabled = !state.maskOverlayEnabled; refreshMaskOverlay(); };
  $("tb-mask-ov").addEventListener("click", toggleMaskOverlay);
  $("mi-mask-ov").addEventListener("click", toggleMaskOverlay);

  const setHoldBefore = (active) => {
    if (!state.docId) return;
    state.holdingBefore = active;
    $("tb-before").classList.toggle("is-checked", active);
    updateSplitUI();
  };
  $("tb-before").addEventListener("mousedown", () => setHoldBefore(true));
  window.addEventListener("mouseup", () => { if (state.holdingBefore) setHoldBefore(false); });

  $("preset-select").addEventListener("change", (e) => {
    if (e.target.value) applyPresetKey(e.target.value);
  });
  document.querySelectorAll("[data-preset-cmd]").forEach((btn) => {
    btn.addEventListener("click", () => applyPresetKey(btn.dataset.presetCmd));
  });

  $("chk-face-restore").addEventListener("change", (e) => {
    state.params.face_restore = e.target.checked;
    renderNow(e.target.checked ? "Face AI: Enabled" : "Face AI: Disabled");
  });
  $("sel-upscale").addEventListener("change", (e) => {
    state.params.upscale = e.target.value;
    renderNow(`Super-Res: ${e.target.value}`);
  });
  $("sel-ai-engine").addEventListener("change", (e) => {
    state.params.ai_engine = e.target.value;
    renderNow(`AI Engine: ${e.target.value}`);
  });

  const openExport = () => { if (!state.docId) return; $("exp-status").textContent = ""; $("export-modal").classList.add("is-open"); };
  const closeExport = () => $("export-modal").classList.remove("is-open");
  $("tb-export").addEventListener("click", openExport);
  $("mi-export").addEventListener("click", openExport);
  $("btn-export-x").addEventListener("click", closeExport);
  $("btn-export-cancel").addEventListener("click", closeExport);
  $("exp-quality").addEventListener("input", () => { $("exp-quality-num").value = $("exp-quality").value; });
  $("exp-quality-num").addEventListener("change", () => { $("exp-quality").value = $("exp-quality-num").value; });
  $("exp-wm-opacity").addEventListener("input", () => { $("exp-wm-opacity-num").value = $("exp-wm-opacity").value; });
  $("exp-wm-opacity-num").addEventListener("change", () => { $("exp-wm-opacity").value = $("exp-wm-opacity-num").value; });

  $("btn-export-go").addEventListener("click", async () => {
    if (!state.docId) return;
    $("btn-export-go").disabled = true;
    $("exp-status").textContent = "Rendering full-resolution output...";
    try {
      const fmt = $("exp-format").value;
      const res = await fetch(`/api/documents/${state.docId}/export`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          params: state.params,
          format: fmt,
          quality: Number($("exp-quality").value) || 95,
          save_history: $("exp-save-history").checked,
          resize_preset: $("exp-resize").value,
          watermark_type: $("exp-wm-type").value,
          watermark_text: $("exp-wm-text").value,
          watermark_position: $("exp-wm-pos").value,
          watermark_opacity: Number($("exp-wm-opacity").value) || 55,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Export failed");
      }
      const savedPath = res.headers.get("X-Saved-Path") || "";
      await res.blob();
      if (savedPath) {
        $("st-doc").textContent = `Saved: ${savedPath}`;
        $("exp-status").textContent = `Saved to ${savedPath}`;
      }
      closeExport();
    } catch (err) {
      $("exp-status").textContent = err.message;
    } finally {
      $("btn-export-go").disabled = false;
    }
  });

  const openBatch = () => { $("batch-progress-fill").style.width = "0%"; $("batch-log").textContent = "Ready."; $("batch-modal").classList.add("is-open"); };
  const closeBatch = () => $("batch-modal").classList.remove("is-open");
  $("tb-batch").addEventListener("click", openBatch);
  $("mi-batch").addEventListener("click", openBatch);
  $("btn-empty-batch").addEventListener("click", openBatch);
  $("btn-batch-x").addEventListener("click", closeBatch);
  $("btn-batch-cancel").addEventListener("click", closeBatch);

  $("btn-batch-run").addEventListener("click", async () => {
    const folder = $("batch-folder").value.trim();
    const files = $("batch-files").files;
    if (!folder && (!files || !files.length)) {
      $("batch-log").textContent = "Provide either a local folder path or select files.";
      return;
    }
    $("btn-batch-run").disabled = true;
    $("batch-progress-fill").style.width = "25%";
    $("batch-log").textContent = "Processing batch at full resolution...";
    try {
      let res;
      if (files && files.length) {
        const form = new FormData();
        Array.from(files).forEach((f) => form.append("files", f));
        form.append("params_json", JSON.stringify(state.params));
        form.append("format", $("batch-format").value);
        form.append("quality", $("batch-quality").value);
        res = await fetch("/api/batch/upload", { method: "POST", body: form });
      } else {
        res = await fetch("/api/batch/folder", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            folder_path: folder,
            params: state.params,
            format: $("batch-format").value,
            quality: Number($("batch-quality").value) || 95,
          }),
        });
      }
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Batch failed");
      $("batch-progress-fill").style.width = "100%";
      const lines = [`Output folder: ${data.output_dir}`, `Processed: ${data.total} file(s)`, "---"];
      (data.results || []).forEach((r) => {
        lines.push(r.status === "ok" ? `[OK] ${r.filename} -> ${r.output} (${r.ms} ms)` : `[ERR] ${r.filename}: ${r.error}`);
      });
      $("batch-log").textContent = lines.join("\n");
    } catch (err) {
      $("batch-progress-fill").style.width = "0%";
      $("batch-log").textContent = `Error: ${err.message}`;
    } finally {
      $("btn-batch-run").disabled = false;
    }
  });

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    const k = e.key.toLowerCase();
    if (e.ctrlKey && e.shiftKey && k === "c") { e.preventDefault(); copySettings(); }
    else if (e.ctrlKey && e.shiftKey && k === "v") { e.preventDefault(); pasteSettings(); }
    else if (e.ctrlKey && k === "o") { e.preventDefault(); triggerOpen(); }
    else if (e.ctrlKey && k === "s") { e.preventDefault(); openExport(); }
    else if (e.ctrlKey && k === "z") { e.preventDefault(); doUndo(); }
    else if (e.ctrlKey && k === "y") { e.preventDefault(); doRedo(); }
    else if (e.ctrlKey && k === "u") { e.preventDefault(); doAutoDev(); }
    else if (e.ctrlKey && k === "r") { e.preventDefault(); doReset(); }
    else if (e.key === " " && !e.repeat) { e.preventDefault(); setHoldBefore(true); }
    else if (e.key === "\\") toggleSplit();
    else if (k === "y") toggleTwoUp();
    else if (k === "j") toggleClip();
    else if (e.key === "+" || e.key === "=") { e.preventDefault(); setZoom(state.zoom * 1.25); }
    else if (e.key === "-" || e.key === "_") { e.preventDefault(); setZoom(state.zoom / 1.25); }
    else if (k === "o") toggleMaskOverlay();
    else if (k === "c") setCropMode(!state.cropMode);
    else if (k === "w") setEyedropperMode(!state.eyedropperMode);
    else if (k === "h") setHealingMode(!state.healingMode);
    else if (e.key === "[") { $("heal-size").value = String(Math.max(4, (Number($("heal-size").value) || 16) - 4)); }
    else if (e.key === "]") { $("heal-size").value = String(Math.min(60, (Number($("heal-size").value) || 16) + 4)); }
    else if (e.key === "0") zoomToFit();
    else if (e.key === "1") zoom100();
    else if (e.key === "=" || e.key === "+") setZoom(state.zoom * 1.25);
    else if (e.key === "-") setZoom(state.zoom / 1.25);
    else if (e.key === "Escape") { setCropMode(false); setEyedropperMode(false); setHealingMode(false); closeExport(); closeBatch(); closeShortcuts(); }
  });
  window.addEventListener("keyup", (e) => { if (e.key === " " && state.holdingBefore) setHoldBefore(false); });

  initParamRows();
  drawHistogram(null);
  drawCurveCanvas();

  fetch("/api/presets").then((r) => r.json()).then(({ presets }) => populatePresets(presets)).catch(() => {});
  fetch("/api/luts").then((r) => r.json()).then(({ luts }) => populateLuts(luts)).catch(() => {});

  fetch("/api/samples").then((r) => r.json()).then(({ samples }) => {
    const list = $("empty-sample-list");
    const menuBox = $("mi-samples-container");
    list.innerHTML = ""; menuBox.innerHTML = "";
    (samples || []).forEach((s) => {
      const openSample = () => { const f = new FormData(); f.append("sample", s.filename); openDocumentForm(f, s.preset); };
      const row = document.createElement("div");
      row.className = "sample-row";
      row.innerHTML = `<span>${s.title} (${s.filename})</span><span class="sample-row-tag">${s.tag}</span>`;
      row.addEventListener("click", openSample);
      list.appendChild(row);
      const mi = document.createElement("button");
      mi.type = "button"; mi.className = "menu-action"; mi.textContent = `Open Sample: ${s.title}`;
      mi.addEventListener("click", openSample);
      menuBox.appendChild(mi);
    });
  }).catch(() => {});

  fetch("/api/status").then((r) => r.json()).then((s) => {
    $("st-gpu").textContent = s.onnx_runtime
      ? `AI: ${s.onnx_runtime}`
      : s.cuda_available
        ? `GPU: ${s.gpu_name}`
        : s.torch_installed
          ? "Device: CPU"
          : "Device: CPU (PyTorch pending)";
    $("ai-face-note").textContent =
      s.face_restore_mode === "codeformer"
        ? "Active: CodeFormer Neural Face Restoration (512px GPU)."
        : s.face_restore_mode === "optical"
          ? "Active: YuNet 5-Point Optical Portrait Refiner (install PyTorch + run setup_models.py to upgrade to CodeFormer)."
          : "Unavailable (OpenCV YuNet weights missing).";
    $("ai-esr-note").textContent = s.realesrgan_ready
      ? "Active: Real-ESRGAN x4v3 + WDN Denoise weights ready."
      : "Weights present in weights/; install PyTorch CUDA to enable Real-ESRGAN super-resolution.";
    $("ai-ckpt-note").textContent = s.checkpoint_ready
      ? `Active: weights/oblique_best.pt (epoch ${s.checkpoint_meta?.epoch ?? "?"}).`
      : "No trained ObliqueNet checkpoint yet. Train with src/train.py to unlock Neural/Hybrid mode.";
  }).catch(() => {});

  const openParam = new URLSearchParams(window.location.search).get("open");
  if (openParam) {
    const f = new FormData();
    f.append("local_path", openParam);
    openDocumentForm(f);
    window.history.replaceState({}, "", window.location.pathname);
  }
})();
