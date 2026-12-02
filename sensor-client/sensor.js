// Phone sensor node: streams camera frames (binary), GPS and IMU (JSON) to the server over one
// WebSocket. Protocol: docs/ARCHITECTURE.md section 4.2 and docs/CAMERA.md.
//
// Reliability features
//  * auto-reconnect with exponential backoff + jitter; immediate retry when the network comes back
//  * dead-link detection: no message from the server for 8 s -> reconnect
//  * JSON messages (GPS, IMU, ...) are queued while offline and replayed after reconnect (bounded);
//    camera frames are never queued (stale video is useless)
//  * credit-based flow control: at most `max_inflight` frames un-acknowledged by the server, so
//    frames never pile up in Wi-Fi buffers (that is what made the old stream lag and freeze)
//  * the server adapts fps / resolution / JPEG quality to the link and its own load ("config")
//  * screen wake lock, re-acquired whenever the page becomes visible again
//
// Extension API for other modules (e.g. wearable.js):
//   SensorLink.send(obj)           queue/send a JSON message
//   SensorLink.on(type, cb)        receive server messages of a given type ("*" = all)
//   SensorLink.connected           boolean
(() => {
  const $ = (id) => document.getElementById(id);
  const params = new URLSearchParams(location.search);
  const store = (k, v) => (v === undefined ? localStorage.getItem("sensor." + k) : localStorage.setItem("sensor." + k, v));
  $("token").value = params.get("token") || store("token") || localStorage.getItem("sensorToken") || "";
  for (const id of ["resolution", "rotation", "maxFps"]) if (store(id)) $(id).value = store(id);
  for (const id of ["useCam", "useGps", "useImu", "autoStart", "autoTorch"]) if (store(id) !== null) $(id).checked = store(id) === "1";

  const QUEUE_MAX = 600;          // JSON messages kept while offline (~2 min of GPS+IMU)
  const DEAD_LINK_MS = 8000;
  let ws = null, token = "", stopped = true, reconnects = 0, backoff = 500, retryTimer = null;
  let lastRx = 0, linkTimer = null, pingTimer = null, statsTimer = null, wakeLock = null;
  let cfg = { fps: 8, quality: 0.65, width: 640, max_inflight: 3 };
  let cam = null, camInfo = null, frameLoopOn = false, seq = 0;
  const inflight = new Map();      // seq -> sent time
  let sentFrames = 0, sentBytes = 0, blockedMs = 0, ackMs = null, lastStats = performance.now();
  const queue = [];
  const handlers = new Map();

  // ------------------------------------------------------------------ UI helpers
  function setStatus(text, cls) { $("status").textContent = text; $("status").className = "pill " + cls; }
  function banner(text, cls = "") { const b = $("banner"); b.textContent = text || ""; b.className = "banner " + cls; b.hidden = !text; }

  if (!window.isSecureContext) {
    banner("This page is not on HTTPS, so the browser blocks the camera and sensors. Open it as https://<server-ip>:8000/sensor/ (use the link or QR code from the dashboard).");
  }

  // ------------------------------------------------------------------ link
  const open = () => ws && ws.readyState === 1;
  function rawSend(obj) { if (open()) { ws.send(JSON.stringify(obj)); return true; } return false; }
  function send(obj) {
    if (rawSend(obj)) return;
    if (obj.type === "ping") return;
    queue.push(obj);
    if (queue.length > QUEUE_MAX) queue.splice(0, queue.length - QUEUE_MAX);
  }
  function on(type, cb) { if (!handlers.has(type)) handlers.set(type, new Set()); handlers.get(type).add(cb); }
  function emit(msg) { handlers.get(msg.type)?.forEach((cb) => cb(msg)); handlers.get("*")?.forEach((cb) => cb(msg)); }
  window.SensorLink = { send, on, get connected() { return open(); } };

  function connect() {
    clearTimeout(retryTimer); retryTimer = null;
    if (stopped) return;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const sock = new WebSocket(`${proto}://${location.host}/ws/sensor?token=${encodeURIComponent(token)}`);
    sock.binaryType = "arraybuffer";
    ws = sock;
    setStatus(reconnects ? "reconnecting" : "connecting", "warn");

    sock.onopen = () => {
      if (ws !== sock) return;
      backoff = 500; lastRx = Date.now(); inflight.clear();
      setStatus("live", "on"); banner("");
      rawSend({ type: "hello", proto: 2, ua: navigator.userAgent, camera: camInfo, gps: $("useGps").checked,
                imu: $("useImu").checked, screen: { w: screen.width, h: screen.height, orientation: screen.orientation?.type } });
      while (queue.length && open()) ws.send(JSON.stringify(queue.shift()));   // replay what was queued offline
    };
    sock.onmessage = (e) => {
      if (ws !== sock) return;
      lastRx = Date.now();
      if (typeof e.data !== "string") return;
      const msg = JSON.parse(e.data);
      switch (msg.type) {
        case "ack": {
          const t = inflight.get(msg.seq);
          if (t !== undefined) { const d = performance.now() - t; ackMs = ackMs == null ? d : 0.8 * ackMs + 0.2 * d; }
          for (const s of inflight.keys()) if (s <= msg.seq) inflight.delete(s);   // acks are in order
          break;
        }
        case "config": cfg = { ...cfg, ...msg }; showCfg(); break;
        case "sping": rawSend({ type: "spong", t: msg.t, pt: Date.now() }); break;
        case "pong": $("rtt").textContent = Date.now() - msg.t; break;
        case "restart_camera": cam?.reopen(); break;
        case "torch":
          if ($("autoTorch").checked && cam) cam.setTorch(!!msg.on).then((ok) => { if (ok) $("overlay").textContent = msg.on ? "flashlight on (dark scene)" : ""; });
          break;
      }
      emit(msg);
    };
    sock.onclose = (e) => {
      if (ws !== sock) return;
      ws = null; inflight.clear();
      if (e.code === 4401) { setStatus("bad token", "err"); banner("The server rejected this device token. Re-open the link / QR code from the dashboard."); stop(); return; }
      if (e.code === 4409) { /* replaced by a newer tab of the same device */ }
      if (stopped) return;
      reconnects++; $("reconnects").textContent = reconnects;
      const delay = Math.min(backoff, 10000) * (0.7 + Math.random() * 0.6);
      backoff = Math.min(backoff * 2, 10000);
      setStatus("reconnecting", "err");
      retryTimer = setTimeout(connect, delay);
    };
    sock.onerror = () => {};
  }

  // dead-link detection + keepalive
  function startLinkTimers() {
    clearInterval(linkTimer); clearInterval(pingTimer); clearInterval(statsTimer);
    linkTimer = setInterval(() => {
      if (open() && Date.now() - lastRx > DEAD_LINK_MS) { console.warn("link dead, reconnecting"); try { ws.close(); } catch {} ws?.onclose?.({ code: 4000 }); }
      if (!open() && !stopped && ws === null && !retryTimer) connect();
    }, 1000);
    pingTimer = setInterval(() => {
      const now = performance.now(), span = (now - lastStats) / 1000;
      rawSend({ type: "ping", t: Date.now(), stats: { sent_fps: +(sentFrames / span).toFixed(1), inflight: inflight.size,
               blocked: +(blockedMs / 1000 / span).toFixed(2), ack_ms: ackMs && Math.round(ackMs) } });
    }, 2000);
    statsTimer = setInterval(() => {
      const now = performance.now(), span = (now - lastStats) / 1000;
      $("fps").textContent = (sentFrames / span).toFixed(1);
      $("kbps").textContent = Math.round(sentBytes * 8 / 1000 / span);
      $("ackms").textContent = ackMs == null ? "-" : Math.round(ackMs);
      $("link").textContent = open() ? `ok · ${inflight.size}/${cfg.max_inflight} in flight` : "down";
      sentFrames = 0; sentBytes = 0; blockedMs = 0; lastStats = now;
    }, 2000);
  }
  window.addEventListener("online", () => { if (!stopped && !open()) { backoff = 500; connect(); } });

  // ------------------------------------------------------------------ camera frames
  function showCfg() {
    const cap = +$("maxFps").value;
    $("cfg").textContent = `${Math.min(cfg.fps, cap)} fps · ${cfg.width}px · q${Math.round(cfg.quality * 100)}`;
  }

  async function frameLoop() {
    if (frameLoopOn) return;
    frameLoopOn = true;
    let next = performance.now();
    while (frameLoopOn) {
      const fps = Math.max(0.5, Math.min(cfg.fps, +$("maxFps").value));
      const wait = next - performance.now();
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      next = Math.max(next + 1000 / fps, performance.now() - 1000 / fps);
      if (!frameLoopOn) break;
      if (!open() || !cam?.ready || document.hidden) continue;
      // stale in-flight frames (ack lost): forget them after 5 s so the stream cannot deadlock
      const now = performance.now();
      for (const [s, t] of inflight) if (now - t > 5000) inflight.delete(s);
      if (inflight.size >= cfg.max_inflight || ws.bufferedAmount > 512 * 1024) { blockedMs += 1000 / fps; continue; }
      const tCap = Date.now();
      const jpeg = await cam.grab({ width: cfg.width, quality: cfg.quality, rotation: +$("rotation").value });
      if (!jpeg || !open()) continue;
      const s = (seq = (seq + 1) >>> 0);
      const packet = new Uint8Array(16 + jpeg.byteLength);
      const dv = new DataView(packet.buffer);
      packet.set([0x53, 0x53, 0x46, 0x31], 0);     // "SSF1"
      dv.setUint32(4, s, true);
      dv.setFloat64(8, tCap, true);
      packet.set(new Uint8Array(jpeg), 16);
      ws.send(packet.buffer);
      inflight.set(s, performance.now());
      sentFrames++; sentBytes += packet.byteLength;
    }
  }

  async function fillCameraList() {
    const list = await SensorCamera.list();
    const sel = $("cameraSelect");
    const saved = store("camera");
    if (list.length && list.some((c) => c.label && !c.label.startsWith("Camera "))) {
      sel.innerHTML = '<option value="environment">Back camera (auto)</option><option value="user">Front camera (auto)</option>' +
        list.map((c) => `<option value="${c.id}">${c.label.replace(/</g, "")}</option>`).join("");
    }
    if (saved && [...sel.options].some((o) => o.value === saved)) sel.value = saved;
  }

  async function openCamera() {
    const sel = $("cameraSelect").value;
    const [w, h] = $("resolution").value.split("x").map(Number);
    const req = sel === "environment" || sel === "user" ? { facingMode: sel } : { deviceId: sel };
    camInfo = await cam.open({ ...req, width: w, height: h });
    $("camres").textContent = `${camInfo.width}×${camInfo.height}`;
    $("torch").hidden = !camInfo.torch;
    rawSend({ type: "hello", proto: 2, ua: navigator.userAgent, camera: camInfo });
  }

  // ------------------------------------------------------------------ GPS (wearable module may replace this)
  let gpsWatch = null;
  function startGps() {
    gpsWatch = navigator.geolocation.watchPosition((p) => {
      const c = p.coords;
      send({ type: "gps", lat: c.latitude, lon: c.longitude, accuracy: c.accuracy, speed: c.speed,
             heading: c.heading, altitude: c.altitude, t: p.timestamp });
      $("gps").textContent = `${c.latitude.toFixed(5)}, ${c.longitude.toFixed(5)} ±${Math.round(c.accuracy)}m`;
    }, (err) => { $("gps").textContent = err.message; }, { enableHighAccuracy: true, maximumAge: 1000, timeout: 10000 });
  }

  // ------------------------------------------------------------------ IMU (wearable module may replace this)
  let imuBuf = [], imuTimer = null;
  function onMotion(e) {
    const a = e.accelerationIncludingGravity || {}, r = e.rotationRate || {};
    imuBuf.push({ t: Date.now(), ax: a.x || 0, ay: a.y || 0, az: a.z || 0, gx: r.alpha || 0, gy: r.beta || 0, gz: r.gamma || 0 });
  }
  function startImu() {
    window.addEventListener("devicemotion", onMotion);
    imuTimer = setInterval(() => {
      if (!imuBuf.length) return;
      send({ type: "imu", samples: imuBuf });
      const s = imuBuf[imuBuf.length - 1];
      $("acc").textContent = Math.hypot(s.ax, s.ay, s.az).toFixed(1);
      $("gyro").textContent = Math.hypot(s.gx, s.gy, s.gz).toFixed(0);
      imuBuf = [];
    }, 200);
  }
  function stopSensors() {
    clearInterval(imuTimer); window.removeEventListener("devicemotion", onMotion);
    if (gpsWatch != null) navigator.geolocation.clearWatch(gpsWatch);
    gpsWatch = null;
  }

  // ------------------------------------------------------------------ wake lock
  async function keepAwake() {
    if (stopped || document.hidden) return;
    try {
      if (!wakeLock || wakeLock.released) wakeLock = await navigator.wakeLock.request("screen");
    } catch { if (!("wakeLock" in navigator)) banner("This browser cannot keep the screen on: disable auto-lock while streaming.", "info"); }
  }
  document.addEventListener("visibilitychange", () => {
    if (stopped) return;
    if (document.hidden) { rawSend({ type: "camera_error", error: "page hidden (screen off or app switched)" }); return; }
    keepAwake();
    if (cam && !cam.ready) cam.reopen();
    if (!open()) { backoff = 500; connect(); }
  });

  // ------------------------------------------------------------------ start / stop
  async function start() {
    token = $("token").value.trim();
    if (!token) { banner("Enter the device token, or open the link / QR code from the dashboard's Devices page."); return; }
    store("token", token);
    for (const id of ["resolution", "rotation", "maxFps"]) store(id, $(id).value);
    for (const id of ["useCam", "useGps", "useImu", "autoStart", "autoTorch"]) store(id, $(id).checked ? "1" : "0");
    store("camera", $("cameraSelect").value);
    stopped = false;

    // iOS 13+: motion permission must be requested from a user gesture
    if ($("useImu").checked && typeof DeviceMotionEvent?.requestPermission === "function") {
      try { await DeviceMotionEvent.requestPermission(); } catch (e) { console.warn(e); }
    }
    if ($("useCam").checked) {
      cam = new SensorCamera($("video"), {
        onError: (m) => { $("overlay").textContent = m; rawSend({ type: "camera_error", error: m }); },
        onInfo: (m) => { $("overlay").textContent = m; },
      });
      cam.onReopen = (info) => { camInfo = info; $("camres").textContent = `${info.width}×${info.height}`; rawSend({ type: "hello", proto: 2, camera: info }); };
      try { await openCamera(); }
      catch (e) {
        const hint = e.name === "NotAllowedError" ? "Camera permission denied: allow it in the browser's site settings." :
          e.name === "NotReadableError" ? "The camera is in use by another app." : e.message;
        banner(hint); stopped = true; cam.close(); cam = null; throw e;
      }
      fillCameraList();
    }
    keepAwake();
    $("setup").hidden = true; $("live").hidden = false;
    showCfg();
    connect();
    startLinkTimers();
    if (cam) frameLoop();
    if ($("useGps").checked) startGps();
    if ($("useImu").checked) startImu();
  }

  function stop() {
    stopped = true; frameLoopOn = false;
    clearTimeout(retryTimer); clearInterval(linkTimer); clearInterval(pingTimer); clearInterval(statsTimer);
    stopSensors();
    const s = ws; ws = null; s?.close();
    cam?.close(); cam = null;
    wakeLock?.release?.(); wakeLock = null;
    setStatus("offline", "off");
    $("setup").hidden = false; $("live").hidden = true;
  }

  // ------------------------------------------------------------------ controls
  $("start").onclick = () => start().catch((e) => { console.error(e); setStatus("error", "err"); });
  $("stop").onclick = () => { store("autoStart", "0"); $("autoStart").checked = false; stop(); };
  $("switchCam").onclick = async () => {
    if (!cam) return;
    const sel = $("cameraSelect");
    const opts = [...sel.options].map((o) => o.value);
    sel.value = opts[(opts.indexOf(sel.value) + 1) % opts.length];
    store("camera", sel.value);
    try { await openCamera(); } catch (e) { banner("Could not switch camera: " + e.message); }
  };
  $("torch").onclick = async () => { if (cam && await cam.setTorch(!cam.torchOn)) $("torch").classList.toggle("on", cam.torchOn); };
  $("useCam").onchange = () => { $("camOptions").hidden = !$("useCam").checked; };
  fillCameraList();

  if ((params.get("autostart") === "1" || store("autoStart") === "1") && $("token").value) {
    start().catch(() => banner("Tap “Start streaming” to begin (the browser needs a tap to allow the camera).", "info"));
  }
})();
