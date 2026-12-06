import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const PRESETS = {
  "1:1  1024x1024": [1024, 1024],
  "2:3  832x1248": [832, 1248],
  "3:2  1248x832": [1248, 832],
  "3:4  896x1184": [896, 1184],
  "4:3  1184x896": [1184, 896],
  "9:16  768x1344": [768, 1344],
  "16:9  1344x768": [1344, 768],
};

let phiBadge = null, phiT0 = 0, phiTimer = null, phiStep = "", phiOurRun = false;
function badge() {
  if (phiBadge) return phiBadge;
  phiBadge = document.createElement("div");
  Object.assign(phiBadge.style, { position: "fixed", top: "56px", left: "50%", transform: "translateX(-50%)",
    zIndex: 99999, padding: "10px 22px", borderRadius: "12px", background: "#1f3a5f", color: "#fff",
    font: "600 20px system-ui, sans-serif", boxShadow: "0 4px 18px rgba(0,0,0,.4)", display: "none", pointerEvents: "none" });
  document.body.appendChild(phiBadge); return phiBadge;
}
function showRun() {
  const b = badge(); const s = ((performance.now() - phiT0) / 1000).toFixed(0);
  b.style.background = "#1f3a5f"; b.style.display = "block";
  b.textContent = `Philattice: generating… ${s} s${phiStep ? " · step " + phiStep : ""}`;
}
function startRun() { phiOurRun = true; phiT0 = performance.now(); phiStep = ""; clearInterval(phiTimer); showRun(); phiTimer = setInterval(showRun, 250); }
function endRun(text, color) { clearInterval(phiTimer); phiTimer = null; phiOurRun = false; const b = badge(); b.style.background = color; b.style.display = "block"; b.textContent = text; }
function isOurs(id) { const n = id != null && app.graph && app.graph.getNodeById(Number(id)); return !!(n && n.comfyClass === "MiniMaxH3MLXSampler"); }
api.addEventListener("executing", (e) => { const d = e.detail; const id = (d && typeof d === "object") ? d.node : d; if (isOurs(id) && !phiOurRun) startRun(); });
api.addEventListener("progress", (e) => { const d = e.detail || {}; if (phiOurRun && d.max) { const v = Math.max(0, d.value - 1); phiStep = v >= 1 && v <= 6 ? `${v}/6` : ""; } });
api.addEventListener("executed", (e) => { const d = e.detail || {}; const t = d.output && d.output.phi_time && d.output.phi_time[0];
  if (t) endRun(`Philattice: done in ${t} s`, "#2e7d4f"); });
api.addEventListener("execution_error", () => { if (phiOurRun) endRun("Philattice: error, see console", "#8b2a2a"); });
api.addEventListener("execution_success", () => { if (phiOurRun) endRun("Philattice: done (cached)", "#2e7d4f"); });

const TITLE = "Philattice · MiniMax-H3 (MLX)";
app.registerExtension({
  name: "phi.h3mlx.autoload",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "MiniMaxH3MLXSampler") return;
    const orig = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (msg) {
      orig?.apply(this, arguments);
      const t = msg && msg.phi_time && msg.phi_time[0];
      if (t) { this.title = `${TITLE} — ${t} s`; this.setDirtyCanvas?.(true, true); }
      this.phiRefreshHistory?.();
    };
  },

  async nodeCreated(node) {
    if (node.comfyClass !== "MiniMaxH3MLXSampler") return;
    const wdg = (name) => node.widgets.find(w => w.name === name);
    const aw = wdg("aspect"), ww = wdg("width"), hwgt = wdg("height");
    if (aw && ww && hwgt) {
      const applyPreset = (v) => {
        const p = PRESETS[v];
        if (p) { ww.value = p[0]; hwgt.value = p[1]; node.setDirtyCanvas?.(true, true); }
      };
      const origA = aw.callback;
      aw.callback = (v) => { origA?.(v); applyPreset(v); };
      const markCustom = () => {
        const p = PRESETS[aw.value];
        if (p && (ww.value !== p[0] || hwgt.value !== p[1])) {
          aw.value = "custom"; node.setDirtyCanvas?.(true, true);
        }
      };
      const origW = ww.callback, origH = hwgt.callback;
      ww.callback = function () { const r = origW?.apply(this, arguments); markCustom(); return r; };
      hwgt.callback = function () { const r = origH?.apply(this, arguments); markCustom(); return r; };
      applyPreset(aw.value);
    }

    const NONE = "— prompt history —";
    let map = {};
    const pw = () => wdg("prompt");
    const hist = node.addWidget("combo", "history", NONE, (v) => {
      if (map[v] !== undefined) { const w = pw(); if (w) w.value = map[v]; node.setDirtyCanvas?.(true, true); }
    }, { values: [NONE] });
    hist.serialize = false;
    const dw = node.addWidget("button", "delete from history", null, async () => {
      const v = hist.value; if (map[v] === undefined) return;
      try {
        await fetch("/phi_h3/history/delete", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ prompt: map[v] }) });
      } catch (e) { console.error("[philattice] delete", e); }
      node.phiRefreshHistory?.();
    });
    dw.serialize = false;
    node.phiRefreshHistory = async () => {
      try {
        const r = await fetch("/phi_h3/history"); const items = await r.json();
        map = {}; const vals = [NONE];
        for (const it of items) {
          let lbl = it.t.slice(5, 16) + "  " + (it.prompt.length > 60 ? it.prompt.slice(0, 60) + "…" : it.prompt);
          while (map[lbl] !== undefined) lbl += " ";
          map[lbl] = it.prompt; vals.push(lbl);
        }
        hist.options.values = vals; hist.value = NONE;
      } catch (e) { console.error("[philattice] history", e); }
    };
    node.phiRefreshHistory();
  },
  async setup() {
    try {
      if (app.graph && app.graph.extra && app.graph.extra.phi_version === 8) return;
      const r = await fetch(new URL("./phi_h3_workflow.json", import.meta.url));
      const wf = await r.json();
      await app.loadGraphData(wf, true, true, "Philattice MiniMax-H3");
    } catch (e) { console.error("[philattice] autoload failed", e); }
  }
});
