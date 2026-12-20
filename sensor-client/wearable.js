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
  let imuBuf = [], lastSample = null;
  let fallTimer = null, fallEventId = null;
  let recording = null;
  let lastFix = null;
  let sosHold = null;
  let motionSeen = false, motionWatchdog = null, wakeLock = null, permissionState = {};

  // ---------- IMU (~60 Hz device rate, batched 5x per second) ----------
  function onMotion(e) {
    motionSeen = true;
    const a = e.accelerationIncludingGravity || {}, r = e.rotationRate || {};
    // rotationRate: alpha = about z, beta = about x, gamma = about y (deg/s)
    lastSample = {
      t: Date.now(),
      ax: ACC_SIGN * (a.x || 0), ay: ACC_SIGN * (a.y || 0), az: ACC_SIGN * (a.z || 0),
      gx: r.beta || 0, gy: r.gamma || 0, gz: r.alpha || 0,
    };
    imuBuf.push(lastSample);
    if (imuBuf.length > 3000) imuBuf.splice(0, imuBuf.length - 3000); // ~50 s cap while disconnected
  }

  function startImu() {
    window.addEventListener("devicemotion", onMotion);
    // no events at all usually means: permission denied (iOS), no sensor, or page not on HTTPS
    clearTimeout(motionWatchdog);
    motionWatchdog = setTimeout(() => {
      if (motionSeen) return;
      const why = !window.isSecureContext ? "page is not on HTTPS"
        : permissionState.motion === "denied" ? "motion permission denied"
        : typeof DeviceMotionEvent === "undefined" ? "no motion sensor" : "no motion events from the browser";
      sensorError("imu", why, "Motion sensors are not working (" + why + "). Falls cannot be detected." +
        (IS_IOS ? " On iPhone: Settings > Safari > Motion & Orientation Access, then reload." : ""));
    }, 3000);
    imuTimer = setInterval(() => {
      if (!imuBuf.length) return;
      // after a throttled timer the buffer can be large: send in chunks the server handles easily
      while (imuBuf.length) send({ type: "imu", samples: imuBuf.splice(0, 120) });
      const s = lastSample;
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
      setText("gps", `${c.latitude.toFixed(5)}, ${c.longitude.toFixed(5)} ±${Math.round(c.accuracy)}m` +
        (c.accuracy > 100 ? " (approximate)" : ""));
      checkCoarse(c.accuracy);
    }, (err) => {
      setText("gps", err.message);
      if (err.code === 1) {
        sensorError("gps", "permission denied", "Location permission is off, so zones and routes cannot work." +
          (IS_IOS ? " Settings > Privacy > Location Services > Safari Websites: While Using." :
                    " Tap the lock icon in the address bar > Permissions > Location: Allow."));
      } else if (err.code === 2) {
        sensorError("gps", "position unavailable", null);
      } // code 3 (timeout) is normal indoors; watchPosition keeps trying
    }, { enableHighAccuracy: true, maximumAge: 1000, timeout: 15000 });
  }

  // A fix worse than ~100 m is not GPS: it comes from Wi-Fi / mobile network positioning (or the
  // phone only allows "approximate" location) and is often off by a few hundred metres.
  let coarseRun = 0, coarseWarned = false;
  function checkCoarse(acc) {
    coarseRun = acc > 100 ? coarseRun + 1 : 0;
    if (coarseRun === 0 && coarseWarned) {
      coarseWarned = false;
      send({ type: "sensor_error", sensor: "gps", error: "" });
      banner("GPS lock acquired.", 4000);
    }
    if (coarseRun < 5 || coarseWarned) return;
    coarseWarned = true;
    sensorError("gps", "approximate location ±" + Math.round(acc) + "m",
      "Location is approximate (±" + Math.round(acc) + " m): the phone is using Wi-Fi or the mobile network, not GPS." +
      (IS_IOS ? " Settings > Privacy > Location Services > Safari Websites: turn Precise Location on."
              : " Settings > Location: turn on Google Location Accuracy and give the browser Precise location.") +
      " Move near a window or outside for a GPS lock. Laptops have no GPS chip.");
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

  // ---------- permissions, background, wake lock ----------
  // Must be called from a user gesture (the Start button) because of iOS.
  async function requestPermissions(o) {
    if (o.imu && typeof DeviceMotionEvent?.requestPermission === "function") {
      try { permissionState.motion = await DeviceMotionEvent.requestPermission(); }
      catch (e) { permissionState.motion = "denied"; }
    }
    return permissionState;
  }

  function sensorError(sensor, error, userText) {
    send({ type: "sensor_error", sensor, error });
    if (userText) banner(userText);
  }

  async function keepAwake() {
    try { if (!wakeLock || wakeLock.released) wakeLock = await navigator.wakeLock?.request("screen"); } catch {}
  }

  function onVisibility() {
    const state = document.visibilityState === "hidden" ? "hidden" : "visible";
    send({ type: "visibility", state });
    if (state === "visible") {
      keepAwake(); // the wake lock is released whenever the page is hidden
      banner("Monitoring paused while this page was in the background. Keep it open and the screen on.", 6000);
    }
  }

  function banner(text, ms = 0) {
    const el = $("banner");
    if (!el) return;
    el.textContent = text;
    el.hidden = false;
    clearTimeout(banner.t);
    if (ms) banner.t = setTimeout(() => { el.hidden = true; }, ms);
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
      if (permissionState.motion === "denied") sensorError("imu", "motion permission denied", null);
      document.addEventListener("visibilitychange", onVisibility);
      keepAwake();
      startBattery();
      bindSos();
      $("fallOkBtn") && ($("fallOkBtn").onclick = fallOk);
      $("recBtn") && ($("recBtn").onclick = toggleRecording);
    },
    stop() {
      window.removeEventListener("devicemotion", onMotion);
      clearInterval(imuTimer); clearInterval(batteryTimer); clearInterval(fallTimer); clearTimeout(motionWatchdog);
      document.removeEventListener("visibilitychange", onVisibility);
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
    requestPermissions,
    get options() { return opts; },
  };
})();
