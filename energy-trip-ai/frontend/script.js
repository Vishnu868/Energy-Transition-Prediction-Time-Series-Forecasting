// EnergyTripAI frontend: upload page (index.html) and dashboard (dashboard.html).
// When served by FastAPI the API is same-origin; when opened from file:// it defaults to localhost:8000.
const API = location.protocol.startsWith("http") ? "" : "http://localhost:8000";
const COLORS = { Normal: "#2e7d4f", Warning: "#c9971c", Trip: "#c0392b", accent: "#2f5d9e", grey: "#8c96a3" };

function store(key, value) {
  try { sessionStorage.setItem(key, JSON.stringify(value)); return true; } catch (e) { return false; }
}
function load(key) {
  try { return JSON.parse(sessionStorage.getItem(key)); } catch (e) { return null; }
}
const fmtW = (w) => (w >= 1000 ? (w / 1000).toFixed(2) + " kW" : Math.round(w) + " W");
const shortTime = (t) => String(t).slice(11, 16);

// ------------------------------------------------------------------ upload page
function initUpload() {
  const form = document.getElementById("analyze-form");
  const file = document.getElementById("file");
  const drop = document.getElementById("drop");
  const status = document.getElementById("status");
  const label = document.getElementById("file-label");
  const upd = () => {
    const v = +document.getElementById("voltage").value, a = +document.getElementById("breaker").value;
    const r = { residential: 0.8, commercial: 0.85, industrial: 0.9 }[document.getElementById("location").value];
    document.getElementById("pmax").textContent = Math.round(v * a);
    document.getElementById("pwarn").textContent = Math.round(v * a * r);
  };
  ["voltage", "breaker", "location"].forEach((id) => document.getElementById(id).addEventListener("input", upd));
  file.addEventListener("change", () => { if (file.files[0]) label.textContent = file.files[0].name; });
  ["dragover", "dragenter"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer.files.length) { file.files = e.dataTransfer.files; label.textContent = file.files[0].name; }
  });
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!file.files[0]) return;
    const btn = document.getElementById("go");
    btn.disabled = true; status.className = "status"; status.textContent = "Uploading and analysing…";
    const fd = new FormData();
    fd.append("file", file.files[0]);
    fd.append("voltage", document.getElementById("voltage").value);
    fd.append("breaker_amps", document.getElementById("breaker").value);
    fd.append("location_type", document.getElementById("location").value);
    try {
      const r = await fetch(API + "/api/predict", { method: "POST", body: fd });
      const body = await r.json();
      if (!r.ok) throw new Error(body.detail || r.statusText);
      if (!store("etai_result", body)) throw new Error("result too large for browser storage");
      location.href = "dashboard.html";
    } catch (err) {
      status.className = "status error"; status.textContent = "Error: " + err.message;
      btn.disabled = false;
    }
  });
}

// ------------------------------------------------------------------ dashboard
function initDashboard() {
  const R = load("etai_result");
  if (!R) {
    document.querySelector("main").innerHTML =
      '<div class="card">No analysis found. <a href="index.html">Upload a CSV first.</a></div>';
    return;
  }
  const s = R.settings, c = R.classification, st = R.stability;
  // KPIs
  const pc = document.getElementById("pred-class");
  pc.textContent = c.predicted_class; pc.className = "kpi-value " + c.predicted_class;
  document.getElementById("pred-prob").textContent =
    `P(Trip) ${(100 * c.probabilities.Trip).toFixed(1)} % · P(Warning) ${(100 * c.probabilities.Warning).toFixed(1)} %`;
  const sc = document.getElementById("score");
  sc.textContent = st.score; sc.className = "kpi-value " + (st.score >= 70 ? "Normal" : st.score >= 40 ? "Warning" : "Trip");
  document.getElementById("score-band").textContent = st.band;
  document.getElementById("peak").textContent = fmtW(R.forecast.peak_w);
  document.getElementById("peak-sub").textContent = `${(100 * R.forecast.peak_w / s.p_max_w).toFixed(0)} % of P_max`;
  document.getElementById("limit").textContent = fmtW(s.p_max_w);
  document.getElementById("limit-sub").textContent = `${s.voltage} V × ${s.breaker_amps} A · warn at ${fmtW(s.p_warn_w)}`;

  const base = { responsive: true, maintainAspectRatio: false, animation: false,
                 plugins: { legend: { labels: { boxWidth: 12 } } } };
  // timeline
  const H = R.history, F = R.forecast;
  const labels = H.times.concat(F.times);
  const n = H.times.length;
  const pad = (arr, before, after) => Array(before).fill(null).concat(arr, Array(after).fill(null));
  const btMap = Object.fromEntries(H.one_step_forecast.times.map((t, i) => [t, H.one_step_forecast.power_w[i]]));
  new Chart(document.getElementById("timeline"), {
    type: "line",
    data: { labels: labels.map(shortTime), datasets: [
      { label: "Observed power (W)", data: pad(H.power_w, 0, F.times.length), borderColor: COLORS.accent, pointRadius: 0, borderWidth: 1.5 },
      { label: "1-step LSTM forecast (backtest)", data: H.times.map((t) => btMap[t] ?? null).concat(Array(F.times.length).fill(null)),
        borderColor: COLORS.grey, borderDash: [3, 3], pointRadius: 0, borderWidth: 1 },
      { label: "10-min forecast", data: pad(F.power_w, n, 0), borderColor: COLORS.Trip, pointRadius: 2, borderWidth: 2 },
      { label: "P_max", data: labels.map(() => s.p_max_w), borderColor: COLORS.Trip, borderDash: [6, 4], pointRadius: 0, borderWidth: 1 },
      { label: "P_warn", data: labels.map(() => s.p_warn_w), borderColor: COLORS.Warning, borderDash: [6, 4], pointRadius: 0, borderWidth: 1 },
    ] },
    options: { ...base, scales: { x: { ticks: { maxTicksLimit: 12 } }, y: { title: { display: true, text: "W" } } } },
  });
  // probabilities
  new Chart(document.getElementById("probs"), {
    type: "bar",
    data: { labels: Object.keys(c.probabilities), datasets: [{ data: Object.values(c.probabilities),
      backgroundColor: Object.keys(c.probabilities).map((k) => COLORS[k]) }] },
    options: { ...base, plugins: { legend: { display: false } }, scales: { y: { min: 0, max: 1 } } },
  });
  document.getElementById("steps").innerHTML = "<tr><th>Time</th><th>Forecast</th><th>State</th></tr>" +
    F.times.map((t, i) => `<tr><td>${shortTime(t)}</td><td>${fmtW(F.power_w[i])}</td><td class="${F.states[i]}">${F.states[i]}</td></tr>`).join("");
  // risk line
  new Chart(document.getElementById("riskline"), {
    type: "line",
    data: { labels: c.history_times.map(shortTime), datasets: [
      { label: "P(Trip in next 10 min)", data: c.history_probabilities.trip, borderColor: COLORS.Trip, pointRadius: 0, fill: false },
      { label: "P(Warning)", data: c.history_probabilities.warning, borderColor: COLORS.Warning, pointRadius: 0, fill: false },
    ] },
    options: { ...base, scales: { y: { min: 0, max: 1 }, x: { ticks: { maxTicksLimit: 10 } } } },
  });
  // fault ranking
  const fr = R.fault_ranking;
  if (fr.available) {
    new Chart(document.getElementById("faults"), {
      type: "bar",
      data: { labels: fr.ranking.map((d) => d.appliance), datasets: [{ label: "Risk share",
        data: fr.ranking.map((d) => d.risk_share), backgroundColor: COLORS.accent }] },
      options: { ...base, indexAxis: "y", plugins: { legend: { display: false } } },
    });
    const top = fr.ranking[0];
    document.getElementById("fault-note").textContent =
      `Top contributor: ${top.appliance} (${fmtW(top.recent_mean_w)} mean, peak ${fmtW(top.recent_peak_w)}, z = ${top.anomaly_z.toFixed(2)}) over the last ${fr.window_minutes} min.`;
  } else {
    document.getElementById("fault-note").textContent = fr.note;
  }
  // SHAP
  const ex = R.explanation || {};
  if (ex.features) {
    const feats = ex.features.slice(0, 8);
    new Chart(document.getElementById("shap"), {
      type: "bar",
      data: { labels: feats.map((d) => d.feature), datasets: [{ label: `SHAP towards "${ex.class}"`,
        data: feats.map((d) => d.shap), backgroundColor: feats.map((d) => (d.shap >= 0 ? COLORS.Trip : COLORS.Normal)) }] },
      options: { ...base, indexAxis: "y" },
    });
    document.getElementById("shap-note").textContent =
      `Positive bars push the prediction towards "${ex.class}", negative bars push it away (summed over the 10-minute input window).`;
  } else {
    document.getElementById("shap-note").textContent = "SHAP explanation unavailable" + (ex.error ? ": " + ex.error : ".");
  }
  const d = R.data, adf = R.diagnostics.adf_recent;
  document.getElementById("meta").innerHTML =
    `Data: ${d.rows.toLocaleString()} minutes, ${d.start} → ${d.end}; mean ${fmtW(d.mean_power_w)}, max ${fmtW(d.max_power_w)}. ` +
    `Observed minutes above P_max: ${R.observed_events.minutes_over_p_max} (${(100 * R.observed_events.share_over_p_max).toFixed(2)} %). ` +
    (adf.p_value !== null ? `ADF on the recent series: statistic ${adf.statistic.toFixed(2)}, p = ${adf.p_value.toExponential(2)}.` : "");
}

document.addEventListener("DOMContentLoaded", () => {
  if (document.getElementById("analyze-form")) initUpload();
  if (document.getElementById("timeline")) initDashboard();
});
