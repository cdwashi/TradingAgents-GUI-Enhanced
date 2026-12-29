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
    #tab-swing .swing-changed { color: var(--warning, #d29922); font-weight: 600; }
    #tab-swing .swing-ok { color: var(--success, #3fb950); font-weight: 600; }
    #tab-swing .swing-bad { color: var(--danger, #e5534b); font-weight: 600; }
    #tab-swing ol.swing-steps { margin: .25rem 0 .75rem 1.25rem; padding: 0; line-height: 1.6; }
    #tab-swing textarea { width: 100%; min-height: 3.2rem; font-family: inherit; }
    #tab-swing .swing-alert { display: inline-block; margin: 0 .3rem .2rem 0; padding: 0 .4rem;
      border-radius: 4px; background: rgba(210,153,34,.15); }`;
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
        <div class="card" id="swing-schwab-card">
          <h2 class="card-title">Schwab market data</h2>
          <p class="form-hint">Uses thinkorswim's own daily candles and live option chains (IV, greeks).
            Market data only: the app cannot see your accounts or place orders. When Schwab is not
            connected or has a problem, the app uses Yahoo Finance and says so in each report.</p>
          <div id="swing-schwab-status" class="form-hint">Checking…</div>
          <details id="swing-schwab-creds"><summary class="form-hint">App key and secret</summary>
            <div class="form-row">
              <div class="form-group flex1"><label for="swing-schwab-key">App key (Client ID)</label>
                <input id="swing-schwab-key" type="password" autocomplete="off"></div>
              <div class="form-group flex1"><label for="swing-schwab-secret">Secret</label>
                <input id="swing-schwab-secret" type="password" autocomplete="off"></div>
            </div>
            <div class="btn-row"><button class="btn btn-ghost btn-sm" id="swing-schwab-save">Save key and secret</button></div>
          </details>
          <div id="swing-schwab-login">
            <ol class="swing-steps">
              <li><button class="btn btn-primary btn-sm" id="swing-schwab-open">Open Schwab sign-in</button>
                and sign in, then approve access.</li>
              <li>Schwab sends you to a page that <b>won't load</b> (https://127.0.0.1/…). That's expected:
                copy the <b>whole address</b> from the browser's address bar.</li>
              <li>Paste it here and press Connect <b>within 30 seconds</b> (the code expires quickly; if it
                fails, just start again at step 1).</li>
            </ol>
            <textarea id="swing-schwab-url" placeholder="https://127.0.0.1/?code=…&amp;session=…"></textarea>
            <div class="btn-row">
              <button class="btn btn-primary btn-sm" id="swing-schwab-connect">Connect</button>
              <button class="btn btn-ghost btn-sm" id="swing-schwab-test">Test connection</button>
              <button class="btn btn-danger btn-sm" id="swing-schwab-disconnect">Disconnect</button>
            </div>
          </div>
          <div id="swing-schwab-result" class="form-hint"></div>
        </div>
        <div class="card" id="swing-watch-card">
          <h2 class="card-title">Watchlist</h2>
          <p class="form-hint">Each weekday after the close, the app scans these tickers: it saves today's
            option IV (which IV rank needs to build its history) and flags trend-line crosses, RSI extremes,
            squeezes firing, IV rank extremes and earnings coming up. Nothing is sent anywhere.</p>
          <div class="form-row">
            <div class="form-group flex1" style="flex:3 1 16rem"><label for="swing-watch-tickers">Tickers</label>
              <textarea id="swing-watch-tickers" placeholder="AAPL, MSFT, NVDA"></textarea></div>
            <div class="form-group flex1"><label for="swing-watch-time">Run at (New York time)</label>
              <input id="swing-watch-time" type="text" value="16:30" autocomplete="off">
              <label style="margin-top:.4rem"><input type="checkbox" id="swing-watch-enabled" checked> Nightly scan on</label></div>
          </div>
          <div class="btn-row">
            <button class="btn btn-primary btn-sm" id="swing-watch-save">Save watchlist</button>
            <button class="btn btn-ghost btn-sm" id="swing-watch-run">Scan now</button>
          </div>
          <div id="swing-watch-status" class="form-hint"></div>
          <div id="swing-watch-result"></div>
        </div>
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
    document.getElementById("swing-schwab-save").addEventListener("click", schwabSave);
    document.getElementById("swing-schwab-open").addEventListener("click", schwabOpen);
    document.getElementById("swing-schwab-connect").addEventListener("click", schwabConnect);
    document.getElementById("swing-schwab-test").addEventListener("click", schwabTest);
    document.getElementById("swing-schwab-disconnect").addEventListener("click", schwabDisconnect);
    document.getElementById("swing-watch-save").addEventListener("click", watchSave);
    document.getElementById("swing-watch-run").addEventListener("click", watchRun);
  }

  // ---- Schwab -------------------------------------------------------------
  function schwabRender(st) {
    const el = document.getElementById("swing-schwab-status");
    let html;
    if (!st.configured) {
      html = `<span class="swing-bad">Not set up.</span> Enter the app key and secret from the Schwab developer portal first.`;
      document.getElementById("swing-schwab-creds").open = true;
    } else if (st.connected) {
      const days = st.hours_left >= 48 ? `${Math.floor(st.hours_left / 24)} days` : `${st.hours_left} hours`;
      html = `<span class="swing-ok">Connected.</span> Sign in again within ${esc(days)}
        (Schwab requires a fresh sign-in every 7 days; until then the app refreshes access by itself).`;
      if (st.hours_left < 24) html += ` <span class="swing-changed">Sign in again soon.</span>`;
    } else if (st.expires_at) {
      html = `<span class="swing-bad">Sign-in expired.</span> Reports use Yahoo Finance until you sign in again below.`;
    } else {
      html = `<span class="swing-changed">Not connected yet.</span> Follow the three steps below.`;
    }
    if (st.cooling_down && st.last_error) {
      html += `<br><span class="swing-bad">Last Schwab error: ${esc(st.last_error)}.</span> Using Yahoo for a few minutes.`;
    }
    el.innerHTML = html;
    document.getElementById("swing-schwab-key").placeholder = st.configured ? "saved (leave blank to keep)" : "";
    document.getElementById("swing-schwab-secret").placeholder = st.configured ? "saved (leave blank to keep)" : "";
  }

  async function schwabLoad() { schwabRender(await api("/api/schwab/status")); }

  async function schwabSave() {
    const j = await api("/api/schwab/credentials", {
      app_key: document.getElementById("swing-schwab-key").value,
      app_secret: document.getElementById("swing-schwab-secret").value,
    });
    document.getElementById("swing-schwab-key").value = "";
    document.getElementById("swing-schwab-secret").value = "";
    if (!j.ok) { toast((j.errors || ["Not saved"]).join("; "), "error"); return; }
    schwabRender(j);
    toast("Schwab key and secret saved", "success");
  }

  async function schwabOpen() {
    const j = await api("/api/schwab/authorize");
    if (!j.ok) { toast((j.errors || ["Not set up"]).join("; "), "error"); return; }
    window.open(j.url, "_blank", "noopener");
    document.getElementById("swing-schwab-url").focus();
  }

  async function schwabConnect() {
    const box = document.getElementById("swing-schwab-url");
    const out = document.getElementById("swing-schwab-result");
    out.textContent = "Connecting…";
    const j = await api("/api/schwab/connect", { redirect_url: box.value });
    box.value = "";
    if (!j.ok) { out.innerHTML = `<span class="swing-bad">⚠️ ${esc((j.errors || []).join("; "))}</span>`; return; }
    out.innerHTML = `<span class="swing-ok">✅ Connected to Schwab.</span>`;
    schwabRender(j);
  }

  async function schwabTest() {
    const out = document.getElementById("swing-schwab-result");
    out.textContent = "Testing…";
    const j = await api("/api/schwab/diagnose?symbol=AAPL");
    if (!j.ok) { out.innerHTML = `<span class="swing-bad">⚠️ ${esc((j.errors || []).join("; "))}</span>`; return; }
    const ok = (k) => (j[k + "_error"] ? `❌ ${esc(j[k + "_error"])}` : "✅");
    out.innerHTML = `Daily candles ${ok("bars")} · option chains ${ok("chain")} · quotes ${ok("quote")}
      · VIX ${j["bars_$VIX_error"] ? "❌ (Yahoo used for VIX)" : "✅"}
      ${j.last_price ? ` · AAPL last ${esc(j.last_price)}` : ""}`;
  }

  async function schwabDisconnect() {
    const j = await api("/api/schwab/disconnect", {});
    schwabRender(j);
    document.getElementById("swing-schwab-result").textContent = "Disconnected; using Yahoo Finance.";
  }

  // ---- Watchlist ----------------------------------------------------------
  let watchTimer = null;
  function watchRender(j) {
    const cfg = j.config || {};
    if (cfg.tickers && document.activeElement !== document.getElementById("swing-watch-tickers")) {
      document.getElementById("swing-watch-tickers").value = cfg.tickers.join(", ");
      document.getElementById("swing-watch-time").value = cfg.run_time_et || "16:30";
      document.getElementById("swing-watch-enabled").checked = cfg.enabled !== false;
    }
    const p = j.progress || {};
    const status = document.getElementById("swing-watch-status");
    if (p.running) {
      status.textContent = `Scanning ${p.current || "…"} (${p.done} of ${p.total})…`;
      clearTimeout(watchTimer);
      watchTimer = setTimeout(watchLoad, 3000);
    } else {
      status.textContent = j.scan && j.scan.ran_at ? `Last scan ${j.scan.ran_at} (data: ${j.scan.source}).` : "No scan yet.";
    }
    const sc = j.scan || {};
    if (!sc.rows) { document.getElementById("swing-watch-result").innerHTML = ""; return; }
    const n = (v, d = 1) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
    const rows = sc.rows.map((r) => `<tr>
      <td><b>${esc(r.ticker)}</b></td><td class="num">${n(r.close, 2)}</td>
      <td>${esc(r.ma_dir || "–")} (${n(r.vs_ma_pct, 1)}%)</td><td>${esc(r.weekly || "–")}</td>
      <td class="num">${n(r.rsi)}</td><td class="num">${n(r.adx)}</td><td>${esc(r.squeeze || "–")}</td>
      <td class="num">${n(r.rs_long)}</td>
      <td class="num">${r.iv30 == null ? "–" : n(r.iv30) + "%"}</td>
      <td class="num">${r.iv_rank == null ? `<span title="days of IV saved">${esc(r.iv_days || 0)}d</span>` : esc(r.iv_rank)}</td>
      <td class="num">${r.earnings_days == null ? "–" : esc(r.earnings_days) + "d"}</td>
      <td>${(r.alerts || []).map((a) => `<span class="swing-alert">${esc(a)}</span>`).join("") || ""}</td></tr>`).join("");
    document.getElementById("swing-watch-result").innerHTML = `
      <div style="overflow-x:auto"><table class="swing-check-table">
        <thead><tr><th align="left">Ticker</th><th class="num">Close</th><th align="left">Trend line</th>
          <th align="left">Weekly</th><th class="num">RSI</th><th class="num">ADX</th><th align="left">Squeeze</th>
          <th class="num">RS vs SPY</th><th class="num">IV30</th><th class="num">IV rank</th>
          <th class="num">Earnings</th><th align="left">Alerts</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
      ${(sc.errors || []).map((e) => `<p class="swing-bad">⚠️ ${esc(e)}</p>`).join("")}
      <p class="form-hint">IV rank shows days of saved IV until there are enough to rank.
        RS vs SPY is the long-window difference in percentage points.</p>`;
  }

  async function watchLoad() { watchRender(await api("/api/watchlist")); }

  async function watchSave() {
    const j = await api("/api/watchlist", {
      tickers: document.getElementById("swing-watch-tickers").value,
      run_time_et: document.getElementById("swing-watch-time").value.trim(),
      enabled: document.getElementById("swing-watch-enabled").checked,
    });
    if (!j.ok) { toast((j.errors || ["Not saved"]).join("; "), "error"); return; }
    toast("Watchlist saved", "success");
    watchLoad();
  }

  async function watchRun() {
    const j = await api("/api/watchlist/run", {});
    if (!j.ok) { toast((j.errors || ["Could not start"]).join("; "), "error"); return; }
    setTimeout(watchLoad, 800);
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
    schwabLoad();
    watchLoad();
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
      <p class="form-hint">${esc(j.ticker)}, close of ${esc(j.as_of)} (${j.bars} daily bars, data: ${esc(j.source || "Yahoo Finance")}).</p>
      <div style="overflow-x:auto"><table class="swing-check-table">
        <thead><tr><th align="left">Study</th><th class="num">This app</th><th class="num">thinkorswim</th>
          <th class="num">Difference</th><th align="left">Result</th></tr></thead>
        <tbody>${j.rows.map((r) => `<tr>
          <td>${esc(r.label)}</td><td class="num">${fmt(r.ours)}</td><td class="num">${fmt(r.theirs)}</td>
          <td class="num">${r.diff === undefined ? "–" : fmt(r.diff)}</td><td>${icon(r.match)}</td></tr>`).join("")}
        </tbody></table></div>
      <p class="form-hint">${j.source === "Schwab" ? "Schwab volume is thinkorswim's own, so VolumeOsc should match almost exactly."
        : "Volume can differ slightly between data vendors, so within 0.5% counts as a match."}</p>`;
  }

  skeleton();
  const nav = document.getElementById("nav-swing");
  if (nav) nav.addEventListener("click", () => { if (!loaded) { loaded = true; load(); } });
  if (panel.classList.contains("active")) { loaded = true; load(); }
})();
