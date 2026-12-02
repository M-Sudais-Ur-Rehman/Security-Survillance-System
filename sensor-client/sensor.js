// Phone sensor node: streams camera JPEG frames (binary), GPS and IMU (JSON) to the laptop
// over one WebSocket. GPS / IMU / wearable features live in wearable.js. Message formats: docs/ARCHITECTURE.md section 4.2.
(() => {
  const $ = (id) => document.getElementById(id);
  const params = new URLSearchParams(location.search);
  $("token").value = params.get("token") || localStorage.getItem("sensorToken") || "";

  let ws, stream, frameTimer, pingTimer, wakeLock;
  let cfg = { fps: 8, quality: 0.6, width: 640 };
  let sentFrames = 0, fpsTimer;
  const role = () => $("role").value; // camera | wearable | both
  $("role").value = params.get("role") || localStorage.getItem("sensorRole") || "both";
  let stopped = false;

  function setStatus(text, cls) { $("status").textContent = text; $("status").className = "pill " + cls; }
  const send = (obj) => ws && ws.readyState === 1 && ws.send(JSON.stringify(obj));

  async function start() {
    const token = $("token").value.trim();
    if (!token) return alert("Enter the device token from the dashboard (Devices page).");
    localStorage.setItem("sensorToken", token);
    localStorage.setItem("sensorRole", role());
    stopped = false;
    const useCam = $("useCam").checked && role() !== "wearable";

    // iOS 13+: motion permission must be requested from a user gesture
    if ($("useImu").checked && typeof DeviceMotionEvent?.requestPermission === "function") {
      try { await DeviceMotionEvent.requestPermission(); } catch (e) { console.warn(e); }
    }
    if (useCam) {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: $("facing").value, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
      });
      $("video").srcObject = stream;
    }
    try { wakeLock = await navigator.wakeLock?.request("screen"); } catch {}
    $("setup").hidden = true; $("live").hidden = false;
    $("video").hidden = !useCam;
    connect(token);
  }

  function connect(token) {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/sensor?token=${encodeURIComponent(token)}`);
    ws.binaryType = "arraybuffer";
    setStatus("connecting", "off");

    ws.onopen = () => {
      setStatus("live", "on");
      send({ type: "hello", ua: navigator.userAgent, role: role(), kind: "phone", camera: !!stream,
             gps: $("useGps").checked, imu: $("useImu").checked, acc_unit: "m/s2", gyro_unit: "deg/s" });
      if (stream) startFrames();
      Wearable.start(send, { gps: $("useGps").checked, imu: $("useImu").checked, role: role() });
      pingTimer = setInterval(() => send({ type: "ping", t: Date.now() }), 2000);
      fpsTimer = setInterval(() => { $("fps").textContent = sentFrames; sentFrames = 0; }, 1000);
    };
    ws.onmessage = (e) => {
      const msg = JSON.parse(e.data);
      if (msg.type === "config") { cfg = { ...cfg, ...msg }; if (stream) startFrames(); }
      else if (msg.type === "pong") $("rtt").textContent = Date.now() - msg.t;
      else Wearable.onServerMessage(msg);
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

  function stopTimers() {
    clearInterval(frameTimer); clearInterval(pingTimer); clearInterval(fpsTimer);
    Wearable.stop();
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
