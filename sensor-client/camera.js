// Phone camera capture for the sensor node: camera selection, resolution, rotation, torch,
// self-healing (track ended / frozen video -> reopen), and JPEG encoding off the main thread
// (OffscreenCanvas in a worker when available, <canvas> fallback otherwise).
//
//   const cam = new SensorCamera(videoEl, { onError, onInfo });
//   await cam.open({ deviceId | facingMode, width, height });
//   const jpeg = await cam.grab({ width, quality, rotation });   // ArrayBuffer | null
(() => {
  const WORKER_SRC = `
    let canvas, ctx;
    self.onmessage = async (e) => {
      const { id, bitmap, rotation, quality } = e.data;
      try {
        const rot = rotation % 180 !== 0;
        const w = rot ? bitmap.height : bitmap.width, h = rot ? bitmap.width : bitmap.height;
        if (!canvas || canvas.width !== w || canvas.height !== h) { canvas = new OffscreenCanvas(w, h); ctx = canvas.getContext("2d"); }
        ctx.save();
        ctx.translate(w / 2, h / 2); ctx.rotate(rotation * Math.PI / 180);
        ctx.drawImage(bitmap, -bitmap.width / 2, -bitmap.height / 2);
        ctx.restore();
        bitmap.close();
        const blob = await canvas.convertToBlob({ type: "image/jpeg", quality });
        const buf = await blob.arrayBuffer();
        self.postMessage({ id, buf, w, h }, [buf]);
      } catch (err) { self.postMessage({ id, error: String(err) }); }
    };`;

  const canWorker = typeof OffscreenCanvas !== "undefined" && "convertToBlob" in OffscreenCanvas.prototype &&
    typeof createImageBitmap === "function" && typeof Worker !== "undefined";

  class SensorCamera {
    constructor(video, { onError = () => {}, onInfo = () => {} } = {}) {
      this.video = video;
      this.onError = onError;
      this.onInfo = onInfo;
      this.stream = null;
      this.track = null;
      this.constraints = null;
      this.torchOn = false;
      this.worker = null;
      this.pending = new Map();
      this.reqId = 0;
      this.lastVideoTime = -1;
      this.frozenSince = 0;
      this.reopening = false;
      this.canvas = document.createElement("canvas");
      if (canWorker) {
        try {
          this.worker = new Worker(URL.createObjectURL(new Blob([WORKER_SRC], { type: "text/javascript" })));
          this.worker.onmessage = (e) => { const p = this.pending.get(e.data.id); if (p) { this.pending.delete(e.data.id); p(e.data); } };
        } catch { this.worker = null; }
      }
      this.watchdog = setInterval(() => this._watch(), 1000);
    }

    static async list() {
      try {
        const all = await navigator.mediaDevices.enumerateDevices();
        return all.filter((d) => d.kind === "videoinput").map((d, i) => ({ id: d.deviceId, label: d.label || `Camera ${i + 1}` }));
      } catch { return []; }
    }

    async open({ deviceId, facingMode, width = 1280, height = 720, frameRate = 30 } = {}) {
      this.close(false);
      const video = { width: { ideal: width }, height: { ideal: height }, frameRate: { ideal: frameRate, max: 30 } };
      if (deviceId) video.deviceId = { exact: deviceId }; else video.facingMode = { ideal: facingMode || "environment" };
      this.constraints = { deviceId, facingMode, width, height, frameRate };
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
      } catch (e) {
        if (e.name === "OverconstrainedError" || e.name === "NotReadableError") {
          // camera busy or constraints impossible: retry with the loosest request
          stream = await navigator.mediaDevices.getUserMedia({ video: deviceId ? { deviceId } : true, audio: false });
        } else throw e;
      }
      this.stream = stream;
      this.track = stream.getVideoTracks()[0];
      this.track.onended = () => { this.onError("camera track ended"); this._reopenSoon(); };
      this.track.onmute = () => this.onInfo("camera paused by the system");
      this.track.onunmute = () => this.onInfo("");
      this.video.srcObject = stream;
      await this.video.play().catch(() => {});
      this.torchOn = false;
      const s = this.track.getSettings();
      return { width: s.width, height: s.height, label: this.track.label, deviceId: s.deviceId, facing: s.facingMode,
               torch: !!(this.track.getCapabilities?.().torch) };
    }

    get ready() { return !!(this.track && this.track.readyState === "live" && this.video.videoWidth); }
    get size() { return [this.video.videoWidth, this.video.videoHeight]; }

    async setTorch(on) {
      if (!this.track) return false;
      try { await this.track.applyConstraints({ advanced: [{ torch: on }] }); this.torchOn = on; return true; } catch { return false; }
    }

    // Encode the current video frame to JPEG, scaled to `width` (longest side if rotated).
    async grab({ width = 640, quality = 0.65, rotation = 0 } = {}) {
      if (!this.ready) return null;
      const [vw, vh] = this.size;
      const scale = Math.min(1, width / vw);
      const tw = Math.max(2, Math.round(vw * scale)), th = Math.max(2, Math.round(vh * scale));
      if (this.worker) {
        try {
          const bitmap = await createImageBitmap(this.video, { resizeWidth: tw, resizeHeight: th, resizeQuality: "medium" });
          const id = ++this.reqId;
          const res = await new Promise((resolve) => {
            this.pending.set(id, resolve);
            this.worker.postMessage({ id, bitmap, rotation, quality }, [bitmap]);
            setTimeout(() => { if (this.pending.delete(id)) resolve({ error: "encode timeout" }); }, 3000);
          });
          if (!res.error) return res.buf;
          console.warn("worker encode failed, falling back", res.error);
          this.worker = null;
        } catch (e) { console.warn("createImageBitmap failed, falling back", e); this.worker = null; }
      }
      const rot = rotation % 180 !== 0;
      const c = this.canvas;
      c.width = rot ? th : tw; c.height = rot ? tw : th;
      const ctx = c.getContext("2d");
      ctx.save(); ctx.translate(c.width / 2, c.height / 2); ctx.rotate(rotation * Math.PI / 180);
      ctx.drawImage(this.video, -tw / 2, -th / 2, tw, th); ctx.restore();
      const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", quality));
      return blob ? blob.arrayBuffer() : null;
    }

    // Frozen-video watchdog: some phones silently stop delivering frames (camera taken by another
    // app, thermal throttling, page restored from background). Reopen the camera if so.
    _watch() {
      if (!this.track || this.reopening || document.hidden) { this.frozenSince = 0; return; }
      const t = this.video.currentTime;
      if (t !== this.lastVideoTime) { this.lastVideoTime = t; this.frozenSince = 0; return; }
      if (!this.frozenSince) this.frozenSince = Date.now();
      else if (Date.now() - this.frozenSince > 4000) { this.onError("camera frozen, reopening"); this._reopenSoon(0); }
    }

    _reopenSoon(delay = 1000) {
      if (this.reopening || !this.constraints) return;
      this.reopening = true;
      setTimeout(async () => {
        try { const info = await this.open(this.constraints); this.onInfo(""); this.onReopen?.(info); }
        catch (e) { this.onError("camera reopen failed: " + e.message); setTimeout(() => this._reopenSoon(), 3000); }
        finally { this.reopening = false; this.frozenSince = 0; }
      }, delay);
    }

    reopen() { this._reopenSoon(0); }

    close(forget = true) {
      if (this.stream) this.stream.getTracks().forEach((t) => { t.onended = null; t.stop(); });
      this.stream = null; this.track = null;
      if (forget) { this.constraints = null; clearInterval(this.watchdog); this.worker?.terminate(); this.worker = null; }
    }
  }

  window.SensorCamera = SensorCamera;
})();
