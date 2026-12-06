import time
from collections import deque
import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="Smart Fire Alarm Command Center")

bundle = joblib.load("fire_model_bundle.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
feature_cols = bundle["features"]

prev_state_cache = {"tvoc": None, "temp": None}

# تخزين آخر قراءة وسجل آخر 20 قراءة لعرضهم في الداشبورد لحظياً
latest_telemetry = {
    "connected": False,
    "timestamp": "--:--:--",
    "sim_mode": "r",
    "temp": 27.0,
    "hum": 45.0,
    "mq2": 700,
    "flame_ao": 4000,
    "flame_do": 0,
    "state": 0,
    "label": "OK",
    "fire_probability": 0.0,
}
history_log = deque(maxlen=25)


class SensorPayload(BaseModel):
    sim_mode: str = "r"
    temp: float
    hum: float
    mq2: float
    flame_ao: float = 4095.0
    flame_do: int = 0
    pressure_hpa: float = 1013.25
    tvoc_ppb: float | None = None
    eco2_ppm: float | None = None
    raw_h2: float | None = None
    raw_ethanol: float | None = None
    pm25: float | None = None
    nc_fine_sum: float | None = None
    pm_diff_25_10: float = 0.0


def build_feature_vector(d: SensorPayload) -> np.ndarray:
    tvoc = d.tvoc_ppb if d.tvoc_ppb is not None else max(0.0, d.mq2 * 0.5)
    eco2 = d.eco2_ppm if d.eco2_ppm is not None else max(400.0, 400.0 + d.mq2 * 0.2)
    raw_h2 = d.raw_h2 if d.raw_h2 is not None else max(10000.0, 13200.0 - d.mq2 * 0.5)
    raw_eth = d.raw_ethanol if d.raw_ethanol is not None else max(15000.0, 20000.0 - d.mq2 * 1.2)
    pm25 = (
        d.pm25
        if d.pm25 is not None
        else max(0.0, (4095.0 - d.flame_ao) * 0.05 + max(0.0, d.mq2 - 1500) * 0.01)
    )
    nc_fine = d.nc_fine_sum if d.nc_fine_sum is not None else pm25 * 4.0

    temp_hum_ratio = d.temp / (d.hum + 1.0)
    gas_h2_eth_ratio = raw_h2 / (raw_eth + 1.0)
    temp_diff = 0.0 if prev_state_cache["temp"] is None else (d.temp - prev_state_cache["temp"])

    prev_state_cache["tvoc"] = tvoc
    prev_state_cache["temp"] = d.temp

    feat_map = {
        "gas_h2_eth_ratio": gas_h2_eth_ratio,
        "Humidity[%]": d.hum,
        "Raw Ethanol": raw_eth,
        "Pressure[hPa]": d.pressure_hpa,
        "TVOC[ppb]": tvoc,
        "temp_hum_ratio": temp_hum_ratio,
        "Temperature[C]": d.temp,
        "Raw H2": raw_h2,
        "eCO2[ppm]": eco2,
        "PM2.5": pm25,
        "nc_fine_sum": nc_fine,
        "pm_diff_25_10": d.pm_diff_25_10,
        "temp_diff": temp_diff,
    }
    row = [feat_map.get(col, 0.0) for col in feature_cols]
    return np.array([row], dtype=float)


@app.post("/predict")
def predict_fire(data: SensorPayload):
    X_input = build_feature_vector(data)
    X_scaled = scaler.transform(X_input)
    prob_fire = float(model.predict_proba(X_scaled)[0][1])

    if data.flame_do == 1 or prob_fire >= 0.75:
        state, label = 2, "FIRE"
    elif prob_fire >= 0.40:
        state, label = 1, "WARN"
    else:
        state, label = 0, "OK"

    now_str = time.strftime("%H:%M:%S")
    latest_telemetry.update(
        {
            "connected": True,
            "timestamp": now_str,
            "sim_mode": data.sim_mode,
            "temp": round(data.temp, 1),
            "hum": round(data.hum, 1),
            "mq2": int(data.mq2),
            "flame_ao": int(data.flame_ao),
            "flame_do": int(data.flame_do),
            "state": state,
            "label": label,
            "fire_probability": round(prob_fire * 100, 1),
        }
    )
    history_log.appendleft(dict(latest_telemetry))

    print(
        f"[{now_str}] mode={data.sim_mode} | T={data.temp:.1f}C H={data.hum:.0f}% "
        f"MQ2={data.mq2:.0f} DO={data.flame_do} -> {label} ({prob_fire:.3f})"
    )

    return {"state": state, "label": label, "fire_probability": round(prob_fire, 4)}


@app.get("/api/latest")
def get_latest():
    return {"latest": latest_telemetry, "history": list(history_log)}


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>PYRO-AI | ESP32 Thermal & Fire Command Center</title>
<style>
  :root {
    --bg: #07090e;
    --panel: rgba(15, 20, 30, 0.85);
    --border: rgba(255, 255, 255, 0.08);
    --text: #e6edf7;
    --muted: #8b9bb4;
    --ok: #00ff88;
    --warn: #ffb020;
    --fire: #ff3b1f;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, sans-serif; }
  body {
    background: radial-gradient(circle at 50% 0%, #161b29 0%, var(--bg) 65%);
    color: var(--text);
    min-height: 100vh;
    overflow-x: hidden;
    position: relative;
    transition: box-shadow 0.4s ease;
  }
  body.state-fire {
    box-shadow: inset 0 0 110px rgba(255, 59, 31, 0.45);
    animation: alarmPulse 1.1s infinite alternate;
  }
  body.state-warn {
    box-shadow: inset 0 0 80px rgba(255, 176, 32, 0.25);
  }
  @keyframes alarmPulse {
    from { box-shadow: inset 0 0 60px rgba(255, 59, 31, 0.25); }
    to   { box-shadow: inset 0 0 140px rgba(255, 59, 31, 0.65); }
  }

  /* طبقة جمر ولهب متحركة في الخلفية */
  canvas#fireCanvas {
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 0;
    opacity: 0.55;
  }

  .container {
    position: relative;
    z-index: 2;
    max-width: 1200px;
    margin: 0 auto;
    padding: 28px 22px 48px;
  }

  header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    margin-bottom: 26px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--border);
  }
  .brand h1 {
    font-size: 1.55rem;
    letter-spacing: 1.2px;
    background: linear-gradient(90deg, #ff8a3d, #ff3b1f);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .brand p { color: var(--muted); font-size: 0.88rem; margin-top: 4px; }

  .pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 14px;
    border-radius: 999px;
    background: var(--panel);
    border: 1px solid var(--border);
    font-size: 0.85rem;
  }
  .dot {
    width: 9px; height: 9px; border-radius: 50%;
    background: #64748b;
  }
  .dot.live { background: var(--ok); box-shadow: 0 0 10px var(--ok); }

  /* بطاقة الحالة الرئيسية */
  .hero {
    display: grid;
    grid-template-columns: 1.3fr 1fr;
    gap: 20px;
    margin-bottom: 22px;
  }
  @media (max-width: 820px) { .hero { grid-template-columns: 1fr; } }

  .card {
    background: var(--panel);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 22px;
  }

  .status-box {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
    position: relative;
    overflow: hidden;
  }
  .status-label {
    font-size: 0.82rem;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: var(--muted);
  }
  .status-value {
    font-size: 3.1rem;
    font-weight: 800;
    letter-spacing: 2px;
    margin: 6px 0;
    color: var(--ok);
  }
  .state-warn .status-value { color: var(--warn); }
  .state-fire .status-value { color: var(--fire); text-shadow: 0 0 24px rgba(255,59,31,0.7); }

  /* أيقونة شعلة CSS متحركة */
  .flame-wrapper {
    width: 84px; height: 84px;
    display: grid; place-items: center;
    position: relative;
  }
  .flame {
    width: 44px; height: 44px;
    background: linear-gradient(180deg, #fff176 0%, #ff9800 55%, #ff3b1f 100%);
    border-radius: 50% 50% 50% 50% / 65% 65% 35% 35%;
    transform: rotate(-45deg);
    box-shadow: 0 0 30px rgba(255, 87, 34, 0.75);
    animation: flicker 0.6s infinite alternate ease-in-out;
  }
  body:not(.state-fire):not(.state-warn) .flame {
    background: linear-gradient(180deg, #a7ffeb 0%, #00e676 100%);
    box-shadow: 0 0 22px rgba(0, 230, 118, 0.45);
  }
  @keyframes flicker {
    0%   { transform: rotate(-45deg) scale(0.95); }
    100% { transform: rotate(-42deg) scale(1.08); }
  }

  /* شريط احتمالية الخطر */
  .meter-track {
    width: 100%; height: 14px;
    background: rgba(255,255,255,0.07);
    border-radius: 999px;
    overflow: hidden;
    margin: 14px 0 10px;
  }
  .meter-fill {
    height: 100%; width: 0%;
    background: linear-gradient(90deg, #00ff88, #ffb020, #ff3b1f);
    transition: width 0.35s ease;
  }

  /* أزرار المحاكاة السريعة للاختبار في المناقشة */
  .sim-controls {
    display: flex; gap: 10px; flex-wrap: wrap; margin-top: 14px;
  }
  button {
    cursor: pointer;
    border: 1px solid var(--border);
    background: rgba(255,255,255,0.05);
    color: var(--text);
    padding: 8px 14px;
    border-radius: 10px;
    font-size: 0.84rem;
    font-weight: 600;
    transition: 0.2s;
  }
  button:hover { background: rgba(255,255,255,0.12); transform: translateY(-1px); }

  /* شبكة الحساسات */
  .grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-bottom: 22px;
  }
  @media (max-width: 900px) { .grid { grid-template-columns: repeat(2, 1fr); } }
  .metric-title { color: var(--muted); font-size: 0.85rem; }
  .metric-val { font-size: 2rem; font-weight: 700; margin: 8px 0 4px; }
  .metric-sub { font-size: 0.8rem; color: var(--muted); }

  /* سجل القراءات */
  table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.88rem; }
  th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  .badge {
    padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.78rem;
  }
  .badge-OK   { background: rgba(0,255,136,0.15); color: var(--ok); }
  .badge-WARN { background: rgba(255,176,32,0.18); color: var(--warn); }
  .badge-FIRE { background: rgba(255,59,31,0.22); color: var(--fire); }
</style>
</head>
<body>
<canvas id="fireCanvas"></canvas>

<div class="container">
  <header>
    <div class="brand">
      <h1>PYRO-AI // ESP32 MULTI-SENSOR FIRE COMMAND</h1>
      <p>Real-Time Edge Telemetry & RandomForest Inference Engine</p>
    </div>
    <div style="display:flex; gap:10px; align-items:center;">
      <div class="pill"><span id="connDot" class="dot"></span><span id="connText">Waiting for ESP32...</span></div>
      <div class="pill">Last Update: <strong id="lastTime">--:--:--</strong></div>
    </div>
  </header>

  <section class="hero">
    <div class="card status-box">
      <div>
        <div class="status-label">System Threat Status</div>
        <div id="statusText" class="status-value">OK</div>
        <div id="statusDesc" style="color:var(--muted); font-size:0.92rem;">Environment normal. Relay OFF, Buzzer silent.</div>
        <div class="sim-controls">
          <button onclick="simulate('n',27,45,700,4000,0)">Test Normal (n)</button>
          <button onclick="simulate('s',33,40,2800,3900,0)">Test Smoke (s)</button>
          <button onclick="simulate('f',60,25,3200,800,1)">Test Fire (f)</button>
        </div>
      </div>
      <div class="flame-wrapper"><div class="flame"></div></div>
    </div>

    <div class="card">
      <div class="status-label">ML Fire Risk Score</div>
      <div style="display:flex; justify-content:space-between; align-items:baseline; margin-top:8px;">
        <span id="probText" style="font-size:2.4rem; font-weight:800;">0.0%</span>
        <span style="color:var(--muted); font-size:0.85rem;">Mode: <strong id="modeText">r</strong></span>
      </div>
      <div class="meter-track"><div id="meterFill" class="meter-fill"></div></div>
      <div style="color:var(--muted); font-size:0.82rem;">
        Fusion Inputs: LM35 Temp + DHT11 Humidity + MQ-2 Gas + IR Flame
      </div>
    </div>
  </section>

  <section class="grid">
    <div class="card">
      <div class="metric-title">Temperature (LM35)</div>
      <div id="tempVal" class="metric-val">27.0 °C</div>
      <div class="metric-sub">Warn ≥ 45°C | Alarm ≥ 55°C</div>
    </div>
    <div class="card">
      <div class="metric-title">Humidity (DHT11)</div>
      <div id="humVal" class="metric-val">45.0 %</div>
      <div class="metric-sub">Separates steam vs smoke</div>
    </div>
    <div class="card">
      <div class="metric-title">Smoke / Gas (MQ-2)</div>
      <div id="mq2Val" class="metric-val">700</div>
      <div class="metric-sub">ADC 12-bit (0–4095)</div>
    </div>
    <div class="card">
      <div class="metric-title">IR Flame Sensor</div>
      <div id="flameVal" class="metric-val">NO FLAME</div>
      <div id="flameAoSub" class="metric-sub">Analog AO: 4000</div>
    </div>
  </section>

  <section class="card">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <div class="status-label">Live Inference Telemetry Log</div>
      <a href="/docs" style="color:#ff8a3d; font-size:0.82rem; text-decoration:none;">API Docs (/docs) →</a>
    </div>
    <table>
      <thead>
        <tr>
          <th>Time</th>
          <th>Mode</th>
          <th>Temp</th>
          <th>Humidity</th>
          <th>MQ-2</th>
          <th>Flame DO</th>
          <th>Risk Score</th>
          <th>Decision</th>
        </tr>
      </thead>
      <tbody id="logBody"></tbody>
    </table>
  </section>
</div>

<script>
  // تأثير شرارات وجمر خفيف في الخلفية يزيد مع حالة الحريق
  const canvas = document.getElementById('fireCanvas');
  const ctx = canvas.getContext('2d');
  let particles = [];
  let currentState = 0;

  function resize() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
  }
  window.addEventListener('resize', resize);
  resize();

  for (let i = 0; i < 65; i++) {
    particles.push({
      x: Math.random() * canvas.width,
      y: Math.random() * canvas.height,
      r: Math.random() * 2.6 + 0.8,
      vy: Math.random() * 1.4 + 0.4,
      vx: (Math.random() - 0.5) * 0.6,
      alpha: Math.random() * 0.7 + 0.2
    });
  }

  function animateEmbers() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const speedMult = currentState === 2 ? 3.2 : (currentState === 1 ? 1.8 : 0.8);
    for (const p of particles) {
      p.y -= p.vy * speedMult;
      p.x += p.vx;
      if (p.y < -10) { p.y = canvas.height + 10; p.x = Math.random() * canvas.width; }
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = currentState === 2
        ? `rgba(255, 75, 31, ${p.alpha})`
        : (currentState === 1 ? `rgba(255, 176, 32, ${p.alpha * 0.8})` : `rgba(255, 120, 50, ${p.alpha * 0.35})`);
      ctx.fill();
    }
    requestAnimationFrame(animateEmbers);
  }
  animateEmbers();

  async function simulate(mode, temp, hum, mq2, flame_ao, flame_do) {
    await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sim_mode: mode, temp, hum, mq2, flame_ao, flame_do })
    });
    refreshDashboard();
  }

  async function refreshDashboard() {
    try {
      const res = await fetch('/api/latest');
      const data = await res.json();
      const d = data.latest;
      currentState = d.state;

      document.body.className = d.state === 2 ? 'state-fire' : (d.state === 1 ? 'state-warn' : '');
      document.getElementById('statusText').textContent = d.label;
      document.getElementById('statusDesc').textContent =
        d.state === 2 ? 'CRITICAL ALERT! Ventilation fan & rapid buzzer active.' :
        (d.state === 1 ? 'Elevated smoke/heat detected. Warning chirp active.' : 'Environment normal. Relay OFF, Buzzer silent.');

      document.getElementById('probText').textContent = d.fire_probability + '%';
      document.getElementById('meterFill').style.width = Math.min(100, d.fire_probability) + '%';
      document.getElementById('modeText').textContent = d.sim_mode;
      document.getElementById('lastTime').textContent = d.timestamp;

      if (d.connected) {
        document.getElementById('connDot').classList.add('live');
        document.getElementById('connText').textContent = 'Telemetry Stream Active';
      }

      document.getElementById('tempVal').textContent = d.temp + ' °C';
      document.getElementById('humVal').textContent = d.hum + ' %';
      document.getElementById('mq2Val').textContent = d.mq2;
      document.getElementById('flameVal').textContent = d.flame_do === 1 ? 'FLAME DETECTED' : 'NO FLAME';
      document.getElementById('flameAoSub').textContent = 'Analog AO: ' + d.flame_ao;

      const tbody = document.getElementById('logBody');
      tbody.innerHTML = data.history.map(row => `
        <tr>
          <td>${row.timestamp}</td>
          <td>${row.sim_mode}</td>
          <td>${row.temp} °C</td>
          <td>${row.hum}%</td>
          <td>${row.mq2}</td>
          <td>${row.flame_do}</td>
          <td>${row.fire_probability}%</td>
          <td><span class="badge badge-${row.label}">${row.label}</span></td>
        </tr>
      `).join('');
    } catch (e) {}
  }

  setInterval(refreshDashboard, 800);
  refreshDashboard();
</script>
</body>
</html>"""