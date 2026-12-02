// Wearable side of the sensor node: GPS + IMU streaming, activity readout, SOS, fall check,
// labelled data recording and battery. Transport-agnostic: sensor.js passes a send(obj) function.
//
//   Wearable.start(send, {gps: true, imu: true, role: "wearable"})
//   Wearable.stop()
//   Wearable.onServerMessage(msg)   // fall_check | activity | label_ack
//
// Message formats: docs/SENSORS.md.
(() => {
  const $ = (id) => document.getElementById(id);
  const params = new URLSearchParams(location.search);
  // iOS Safari reports accelerationIncludingGravity with the opposite sign to Android/W3C.
  const IS_IOS = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  const ACC_SIGN = params.get("flipacc") === "0" ? 1 : params.get("flipacc") === "1" || IS_IOS ? -1 : 1;

  let send = () => {};
  let opts = {};
  let gpsWatch = null, imuTimer = null, batteryObj = null, batteryTimer = null;
  let imuBuf = [];
  let fallTimer = null, fallEventId = null;
  let recording = null;
  let lastFix = null;
  let sosHold = null;

  // ---------- IMU (~60 Hz device rate, batched 5x per second) ----------
  function onMotion(e) {
    const a = e.accelerationIncludingGravity || {}, r = e.rotationRate || {};
    // rotationRate: alpha = about z, beta = about x, gamma = about y (deg/s)
    imuBuf.push({
      t: Date.now(),
      ax: ACC_SIGN * (a.x || 0), ay: ACC_SIGN * (a.y || 0), az: ACC_SIGN * (a.z || 0),
      gx: r.beta || 0, gy: r.gamma || 0, gz: r.alpha || 0,
    });
  }

  function startImu() {
    window.addEventListener("devicemotion", onMotion);
    imuTimer = setInterval(() => {
      if (!imuBuf.length) return;
      send({ type: "imu", samples: imuBuf });
      const s = imuBuf[imuBuf.length - 1];
      setText("acc", Math.hypot(s.ax, s.ay, s.az).toFixed(1));
      setText("gyro", Math.hypot(s.gx, s.gy, s.gz).toFixed(0));
      imuBuf = [];
    }, 200);
  }

  // ---------- GPS ----------
  function startGps() {
    if (!navigator.geolocation) return setText("gps", "not supported");
    gpsWatch = navigator.geolocation.watchPosition((p) => {
      const c = p.coords;
      lastFix = { lat: c.latitude, lon: c.longitude };
      send({ type: "gps", lat: c.latitude, lon: c.longitude, accuracy: c.accuracy, speed: c.speed,
             heading: c.heading, altitude: c.altitude, t: p.timestamp });
      setText("gps", `${c.latitude.toFixed(5)}, ${c.longitude.toFixed(5)} ±${Math.round(c.accuracy)}m`);
    }, (err) => setText("gps", err.message), { enableHighAccuracy: true, maximumAge: 1000, timeout: 15000 });
  }

  // ---------- battery ----------
  async function startBattery() {
    try {
      batteryObj = await navigator.getBattery?.();
    } catch { batteryObj = null; }
    if (!batteryObj) return;
    const report = () => send({ type: "battery", level: batteryObj.level, charging: batteryObj.charging });
    report();
    batteryObj.addEventListener("levelchange", report);
    batteryTimer = setInterval(report, 60000);
  }

  // ---------- SOS: hold for 1.5 s to avoid pocket presses ----------
  function bindSos() {
    const btn = $("sos");
    if (!btn) return;
    const cancel = () => { clearTimeout(sosHold); sosHold = null; btn.classList.remove("arming"); };
    const arm = (e) => {
      e.preventDefault();
      btn.classList.add("arming");
      sosHold = setTimeout(() => {
        cancel();
        send({ type: "sos", source: "button", ...(lastFix || {}) });
        navigator.vibrate?.([300, 100, 300]);
        flash("SOS sent to the command center");
      }, 1500);
    };
    btn.onpointerdown = arm;
    btn.onpointerup = btn.onpointerleave = btn.onpointercancel = cancel;
  }

  // ---------- fall check ----------
  function showFallCheck(eventId, seconds) {
    fallEventId = eventId;
    const box = $("fallCheck");
    if (!box) return;
    box.hidden = false;
    let left = seconds;
    setText("fallCount", left);
    navigator.vibrate?.([500, 200, 500, 200, 500]);
    clearInterval(fallTimer);
    fallTimer = setInterval(() => {
      left -= 1;
      setText("fallCount", Math.max(left, 0));
      if (left % 5 === 0) navigator.vibrate?.(400);
      if (left <= 0) {
        clearInterval(fallTimer);
        setText("fallMsg", "No answer. Help has been alerted.");
      }
    }, 1000);
  }
  function fallOk() {
    send({ type: "fall_ok", event_id: fallEventId });
    clearInterval(fallTimer);
    $("fallCheck").hidden = true;
    flash("Thanks. The command center knows you are OK.");
  }

  // ---------- labelled data recording ----------
  function toggleRecording() {
    const btn = $("recBtn");
    if (recording) {
      send({ type: "label", label: null });
      recording = null;
      btn.textContent = "Start recording";
      btn.classList.remove("danger");
    } else {
      recording = $("recLabel").value;
      send({ type: "label", label: recording });
      btn.textContent = `Stop (${recording})`;
      btn.classList.add("danger");
    }
  }

  // ---------- helpers ----------
  function setText(id, v) { const el = $(id); if (el) el.textContent = v; }
  function flash(text) {
    const el = $("toast");
    if (!el) return;
    el.textContent = text;
    el.hidden = false;
    clearTimeout(flash.t);
    flash.t = setTimeout(() => { el.hidden = true; }, 3500);
  }
  const ACTIVITY_ICON = { standing: "🧍", sitting: "🪑", lying: "🛌", walking: "🚶", running: "🏃", upstairs: "⬆️",
                          downstairs: "⬇️", jumping: "🤸", unknown: "…" };

  window.Wearable = {
    start(sendFn, o = {}) {
      send = sendFn;
      opts = o;
      $("wearablePanel") && ($("wearablePanel").hidden = o.role === "camera");
      if (o.imu) startImu();
      if (o.gps) startGps();
      startBattery();
      bindSos();
      $("fallOkBtn") && ($("fallOkBtn").onclick = fallOk);
      $("recBtn") && ($("recBtn").onclick = toggleRecording);
    },
    stop() {
      window.removeEventListener("devicemotion", onMotion);
      clearInterval(imuTimer); clearInterval(batteryTimer); clearInterval(fallTimer);
      if (gpsWatch != null) navigator.geolocation.clearWatch(gpsWatch);
      gpsWatch = null; imuBuf = [];
      if (recording) { send({ type: "label", label: null }); recording = null; }
    },
    onServerMessage(msg) {
      if (msg.type === "fall_check") showFallCheck(msg.event_id, msg.seconds || 30);
      else if (msg.type === "activity") {
        setText("activity", `${ACTIVITY_ICON[msg.activity] || ""} ${msg.activity}`);
        setText("activityConf", msg.conf ? `${Math.round(msg.conf * 100)}%` : "");
        setText("steps", msg.steps ?? "-");
      } else if (msg.type === "label_ack") {
        if (msg.saved) flash(msg.ok ? `Saved ${msg.seconds}s of "${msg.saved}"` : "Recording too short, nothing saved");
        else if (msg.ok === false) flash(msg.error || "Recording failed");
      }
    },
    get options() { return opts; },
  };
})();
