// Phone sensor node: streams camera JPEG frames (binary), GPS and IMU (JSON) to the laptop
// over one WebSocket. Message formats: docs/ARCHITECTURE.md section 4.2.
(() => {
  const $ = (id) => document.getElementById(id);
  const params = new URLSearchParams(location.search);
  $("token").value = params.get("token") || localStorage.getItem("sensorToken") || "";

  let ws, stream, frameTimer, pingTimer, gpsWatch, wakeLock;
  let cfg = { fps: 8, quality: 0.6, width: 640 };
  let imuBuf = [], imuTimer, sentFrames = 0, fpsTimer;
  let stopped = false;

  function setStatus(text, cls) { $("status").textContent = text; $("status").className = "pill " + cls; }
  const send = (obj) => ws && ws.readyState === 1 && ws.send(JSON.stringify(obj));

  async function start() {
    const token = $("token").value.trim();
    if (!token) return alert("Enter the device token from the dashboard (Devices page).");
    localStorage.setItem("sensorToken", token);
    stopped = false;

    // iOS 13+: motion permission must be requested from a user gesture
    if ($("useImu").checked && typeof DeviceMotionEvent?.requestPermission === "function") {
      try { await DeviceMotionEvent.requestPermission(); } catch (e) { console.warn(e); }
    }
    if ($("useCam").checked) {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: $("facing").value, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
      });
      $("video").srcObject = stream;
    }
    try { wakeLock = await navigator.wakeLock?.request("screen"); } catch {}
    $("setup").hidden = true; $("live").hidden = false;
    connect(token);
  }

  function connect(token) {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/sensor?token=${encodeURIComponent(token)}`);
    ws.binaryType = "arraybuffer";
    setStatus("connecting", "off");

    ws.onopen = () => {
      setStatus("live", "on");
      send({ type: "hello", ua: navigator.userAgent, camera: !!stream, gps: $("useGps").checked, imu: $("useImu").checked });
      if (stream) startFrames();
      if ($("useGps").checked) startGps();
      if ($("useImu").checked) startImu();
      pingTimer = setInterval(() => send({ type: "ping", t: Date.now() }), 2000);
      fpsTimer = setInterval(() => { $("fps").textContent = sentFrames; sentFrames = 0; }, 1000);
    };
    ws.onmessage = (e) => {
      const msg = JSON.parse(e.data);
      if (msg.type === "config") { cfg = { ...cfg, ...msg }; if (stream) startFrames(); }
      if (msg.type === "pong") $("rtt").textContent = Date.now() - msg.t;
    };
    ws.onclose = (e) => {
      stopTimers();
      if (e.code === 4401) { setStatus("bad token", "err"); return; }
      setStatus("reconnecting", "err");
      if (!stopped) setTimeout(() => connect(token), 2000);
    };
  }

  // ---- camera: draw video to canvas, JPEG-encode, send as binary ----
  function startFrames() {
    clearInterval(frameTimer);
    const video = $("video"), canvas = $("canvas"), ctx = canvas.getContext("2d");
    let busy = false;
    frameTimer = setInterval(() => {
      if (busy || !video.videoWidth || ws.readyState !== 1 || ws.bufferedAmount > 1_000_000) return; // backpressure
      busy = true;
      const scale = Math.min(1, cfg.width / video.videoWidth);
      canvas.width = Math.round(video.videoWidth * scale);
      canvas.height = Math.round(video.videoHeight * scale);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      canvas.toBlob(async (blob) => {
        if (blob && ws.readyState === 1) { ws.send(await blob.arrayBuffer()); sentFrames++; }
        busy = false;
      }, "image/jpeg", cfg.quality);
    }, 1000 / cfg.fps);
  }

  // ---- GPS ----
  function startGps() {
    gpsWatch = navigator.geolocation.watchPosition((p) => {
      const c = p.coords;
      send({ type: "gps", lat: c.latitude, lon: c.longitude, accuracy: c.accuracy, speed: c.speed,
             heading: c.heading, altitude: c.altitude, t: p.timestamp });
      $("gps").textContent = `${c.latitude.toFixed(5)}, ${c.longitude.toFixed(5)} ±${Math.round(c.accuracy)}m`;
    }, (err) => { $("gps").textContent = err.message; }, { enableHighAccuracy: true, maximumAge: 1000, timeout: 10000 });
  }

  // ---- IMU: sample at device rate (~60 Hz), batch and send 5x per second ----
  function onMotion(e) {
    const a = e.accelerationIncludingGravity || {}, r = e.rotationRate || {};
    const s = { t: Date.now(), ax: a.x || 0, ay: a.y || 0, az: a.z || 0, gx: r.alpha || 0, gy: r.beta || 0, gz: r.gamma || 0 };
    imuBuf.push(s);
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

  function stopTimers() {
    clearInterval(frameTimer); clearInterval(pingTimer); clearInterval(imuTimer); clearInterval(fpsTimer);
    window.removeEventListener("devicemotion", onMotion);
    if (gpsWatch != null) navigator.geolocation.clearWatch(gpsWatch);
  }

  function stop() {
    stopped = true;
    stopTimers();
    ws?.close();
    stream?.getTracks().forEach((t) => t.stop());
    wakeLock?.release?.();
    setStatus("offline", "off");
    $("setup").hidden = false; $("live").hidden = true;
  }

  $("start").onclick = () => start().catch((e) => { alert(e.message); setStatus("error", "err"); });
  $("stop").onclick = stop;
})();
