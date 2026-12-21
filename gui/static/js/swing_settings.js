/* Swing Toolkit tab: edit indicator / options-plan settings and check the
 * computed values against a thinkorswim chart. Fork-only; self-contained so
 * upstream changes to app.js / app_v2.js never conflict with it. */
(function () {
  "use strict";

  const panel = document.getElementById("tab-swing");
  if (!panel) return;

  const MA_FIELDS = {
    aema: ["aema_length", "aema_hl_length"],
    kama: ["kama_er_length", "kama_fast", "kama_slow"],
    ema: ["ema_length"],
  };
  const ALL_MA = [].concat(...Object.values(MA_FIELDS));

  // Scoped styles: the app's .form-group sets display:flex, which beats the
  // [hidden] attribute, and number-less text inputs carry the app's styling.
  const style = document.createElement("style");
  style.textContent = `
    #tab-swing [hidden] { display: none !important; }
    #tab-swing .swing-check-table { width: 100%; border-collapse: collapse; margin: .5rem 0; }
    #tab-swing .swing-check-table th, #tab-swing .swing-check-table td {
      padding: .4rem .75rem; border-bottom: 1px solid rgba(127,127,127,.25); white-space: nowrap; }
    #tab-swing .swing-check-table th { font-weight: 600; opacity: .85; }
    #tab-swing .num { text-align: right; font-variant-numeric: tabular-nums; }
    #tab-swing .swing-field { min-width: 13rem; flex: 1 1 13rem; }
    #tab-swing .swing-field select { min-width: 13rem; }
    #tab-swing .swing-changed { color: var(--warning, #d29922); font-weight: 600; }`;
  document.head.appendChild(style);

  let state = null;   // last payload from the server
  let loaded = false;

  const esc = (v) => String(v).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const toast = (msg, type) =>
    (typeof window.showToast === "function" ? window.showToast(msg, type) : console.log(msg));

  function lastWeekday() {
    const d = new Date();
    do { d.setDate(d.getDate() - 1); } while (d.getDay() === 0 || d.getDay() === 6);
    return d.toISOString().slice(0, 10);
  }

  function skeleton() {
    panel.innerHTML = `
      <div class="panel-header">
        <h1>Swing Toolkit</h1>
        <p class="panel-sub">Indicator and options-plan settings used by the Market and Options analysts.
          Changes apply to your next analysis. The defaults are your thinkorswim settings.</p>
      </div>
      <div class="config-cards">
        <div class="card" id="swing-check-card">
          <h2 class="card-title">Check against your thinkorswim chart</h2>
          <p class="form-hint">Read the values off your daily chart for a past close, enter them here and compare.
            Uses the settings below, including unsaved changes.</p>
          <div class="form-row">
            <div class="form-group flex1"><label for="swing-chk-ticker">Ticker</label>
              <input id="swing-chk-ticker" type="text" value="AAPL" autocomplete="off"></div>
            <div class="form-group flex1"><label for="swing-chk-date">Close of</label>
              <input id="swing-chk-date" type="date"></div>
          </div>
          <div class="form-row">
            <div class="form-group flex1"><label for="swing-chk-ma" id="swing-chk-ma-label">Trend line</label>
              <input id="swing-chk-ma" type="text" inputmode="decimal" placeholder="e.g. 337.36"></div>
            <div class="form-group flex1"><label for="swing-chk-rsi">RSI</label>
              <input id="swing-chk-rsi" type="text" inputmode="decimal" placeholder="e.g. 45.4"></div>
            <div class="form-group flex1"><label for="swing-chk-vosc">VolumeOsc (as thinkorswim shows it)</label>
              <input id="swing-chk-vosc" type="text" inputmode="decimal" placeholder="e.g. 1,811.182"></div>
          </div>
          <div class="btn-row"><button class="btn btn-primary btn-sm" id="swing-chk-btn">Check</button></div>
          <div id="swing-chk-result"></div>
        </div>
        <div id="swing-groups"></div>
        <div class="card">
          <div class="btn-row">
            <button class="btn btn-primary" id="swing-save">Save settings</button>
            <button class="btn btn-ghost" id="swing-revert">Discard changes</button>
            <button class="btn btn-danger" id="swing-reset">Reset to my thinkorswim settings</button>
          </div>
          <div id="swing-errors" class="form-hint"></div>
          <p class="form-hint" id="swing-path"></p>
        </div>
      </div>`;
    document.getElementById("swing-chk-date").value = lastWeekday();
    document.getElementById("swing-save").addEventListener("click", save);
    document.getElementById("swing-revert").addEventListener("click", () => render(state));
    document.getElementById("swing-reset").addEventListener("click", reset);
    document.getElementById("swing-chk-btn").addEventListener("click", check);
  }

  function render(p) {
    state = p;
    const groups = {};
    p.fields.forEach((f) => (groups[f.group] = groups[f.group] || []).push(f));
    const html = Object.entries(groups).map(([g, fs]) => `
      <div class="card"><h2 class="card-title">${esc(g)}</h2>
        <div class="form-row" style="flex-wrap:wrap">
          ${fs.map((f) => field(f, p.values[f.key], p.defaults[f.key])).join("")}
        </div></div>`).join("");
    document.getElementById("swing-groups").innerHTML = html;
    document.querySelectorAll("#swing-groups [data-key]").forEach((el) => {
      el.addEventListener("input", onEdit);
      el.addEventListener("change", onEdit);
    });
    document.getElementById("swing-path").textContent = `Saved in ${p.path}`;
    document.getElementById("swing-errors").textContent = "";
    syncMaVisibility();
    markChanged();
  }

  function field(f, value, def) {
    const id = `swing-f-${f.key}`;
    let input;
    if (f.kind === "choice") {
      input = `<select id="${id}" data-key="${f.key}">${f.choices.map(([v, l]) =>
        `<option value="${esc(v)}"${v === value ? " selected" : ""}>${esc(l)}</option>`).join("")}</select>`;
    } else {
      input = `<input id="${id}" data-key="${f.key}" type="text" inputmode="decimal"
                autocomplete="off" value="${esc(value)}" title="${f.min} to ${f.max}">`;
    }
    const defText = f.kind === "choice"
      ? (f.choices.find((c) => c[0] === def) || [def, def])[1] : def;
    return `<div class="form-group swing-field" data-wrap="${f.key}">
        <label for="${id}">${esc(f.label)}</label>${input}
        <span class="form-hint">${esc(f.help)}${f.kind === "choice" ? "" : ` (${f.min} to ${f.max})`} · default <b>${esc(defText)}</b>
          <span class="swing-changed" data-changed="${f.key}" hidden> · changed</span></span>
      </div>`;
  }

  function formValues() {
    const out = {};
    document.querySelectorAll("#swing-groups [data-key]").forEach((el) => {
      out[el.dataset.key] = el.tagName === "SELECT" ? el.value : el.value.trim();
    });
    return out;
  }

  function onEdit(e) {
    if (e.target.dataset.key === "ma_type") syncMaVisibility();
    markChanged();
  }

  function syncMaVisibility() {
    const sel = document.querySelector('#swing-groups [data-key="ma_type"]');
    if (!sel) return;
    const keep = MA_FIELDS[sel.value] || [];
    ALL_MA.forEach((k) => {
      const w = document.querySelector(`[data-wrap="${k}"]`);
      if (w) w.hidden = !keep.includes(k);
    });
    const opt = sel.options[sel.selectedIndex];
    document.getElementById("swing-chk-ma-label").textContent =
      `${opt ? opt.text.split(" (")[0].split(" /")[0] : "Trend line"} value`;
  }

  function markChanged() {
    const v = formValues();
    Object.keys(v).forEach((k) => {
      const flag = document.querySelector(`[data-changed="${k}"]`);
      if (flag) flag.hidden = String(v[k]) === String(state.defaults[k]);
    });
  }

  async function api(url, body) {
    const r = await fetch(url, body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    const j = await r.json().catch(() => ({ ok: false, errors: [`HTTP ${r.status}`] }));
    return j;
  }

  function showErrors(errs) {
    document.getElementById("swing-errors").innerHTML =
      (errs || []).map((e) => `<div style="color:var(--danger,#e5534b)">⚠️ ${esc(e)}</div>`).join("");
  }

  async function load() {
    const p = await api("/api/swing/settings");
    if (!p.fields) { showErrors(p.errors || ["Could not load settings."]); return; }
    render(p);
  }

  async function save() {
    const j = await api("/api/swing/settings", { values: formValues() });
    if (!j.ok) { showErrors(j.errors); toast("Settings not saved", "error"); return; }
    render(j);
    toast("Swing settings saved: they apply to your next analysis", "success");
  }

  let resetArmed = false;
  async function reset() {
    const btn = document.getElementById("swing-reset");
    if (!resetArmed) {
      resetArmed = true;
      btn.textContent = "Click again to reset everything";
      setTimeout(() => { resetArmed = false; btn.textContent = "Reset to my thinkorswim settings"; }, 4000);
      return;
    }
    resetArmed = false;
    btn.textContent = "Reset to my thinkorswim settings";
    const j = await api("/api/swing/settings/reset", {});
    if (j.ok) { render(j); toast("Reset to your thinkorswim settings", "success"); }
  }

  async function check() {
    const out = document.getElementById("swing-chk-result");
    out.innerHTML = `<p class="form-hint">Computing…</p>`;
    const j = await api("/api/swing/check", {
      ticker: document.getElementById("swing-chk-ticker").value,
      date: document.getElementById("swing-chk-date").value,
      values: formValues(),
      tos: {
        ma: document.getElementById("swing-chk-ma").value,
        rsi: document.getElementById("swing-chk-rsi").value,
        vol_osc: document.getElementById("swing-chk-vosc").value,
      },
    });
    if (!j.ok) {
      out.innerHTML = (j.errors || []).map((e) => `<p style="color:var(--danger,#e5534b)">⚠️ ${esc(e)}</p>`).join("");
      return;
    }
    const icon = (m) => (m === true ? "✅ match" : m === false ? "❌ differs" : "–");
    const fmt = (v) => (v === null || v === undefined ? "–"
      : (Math.abs(v) < 0.0005 ? 0 : Number(v)).toLocaleString(undefined, { maximumFractionDigits: 3 }));
    out.innerHTML = `
      <p class="form-hint">${esc(j.ticker)}, close of ${esc(j.as_of)} (${j.bars} daily bars).</p>
      <div style="overflow-x:auto"><table class="swing-check-table">
        <thead><tr><th align="left">Study</th><th class="num">This app</th><th class="num">thinkorswim</th>
          <th class="num">Difference</th><th align="left">Result</th></tr></thead>
        <tbody>${j.rows.map((r) => `<tr>
          <td>${esc(r.label)}</td><td class="num">${fmt(r.ours)}</td><td class="num">${fmt(r.theirs)}</td>
          <td class="num">${r.diff === undefined ? "–" : fmt(r.diff)}</td><td>${icon(r.match)}</td></tr>`).join("")}
        </tbody></table></div>
      <p class="form-hint">Volume can differ slightly between data vendors, so within 0.5% counts as a match.</p>`;
  }

  skeleton();
  const nav = document.getElementById("nav-swing");
  if (nav) nav.addEventListener("click", () => { if (!loaded) { loaded = true; load(); } });
  if (panel.classList.contains("active")) { loaded = true; load(); }
})();
