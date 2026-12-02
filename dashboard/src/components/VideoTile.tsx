// Draws the latest JPEG frame + detection overlays (boxes, skeleton, track id, action, identity) on a canvas.
import { useEffect, useRef, useState } from "react";
import { canOperate, useAuth } from "../lib/auth";
import { FrameMsg, useLive } from "../lib/live";

const SKELETON = [[5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];
const ALERT_ACTIONS = new Set(["falling", "lying", "punching", "running", "hands_up"]);

export default function VideoTile({ deviceId, name }: { deviceId: number; name: string }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const { onFrame, send, health } = useLive();
  const h = health[deviceId];
  const { user } = useAuth();
  const [info, setInfo] = useState<{ people: number; latency: number; recording: boolean }>({ people: 0, latency: 0, recording: false });

  useEffect(() => onFrame(deviceId, (f: FrameMsg) => {
    const img = new Image();
    img.onload = () => {
      const c = canvas.current;
      if (!c) return;
      c.width = f.width; c.height = f.height;
      const ctx = c.getContext("2d")!;
      ctx.drawImage(img, 0, 0);
      ctx.lineWidth = 2; ctx.font = "14px sans-serif";
      for (const d of f.detections) {
        const [x1, y1, x2, y2] = [d.bbox[0] * f.width, d.bbox[1] * f.height, d.bbox[2] * f.width, d.bbox[3] * f.height];
        const color = d.person_id ? "#f59e0b" : ALERT_ACTIONS.has(d.action) ? "#ef4444" : "#22c55e";
        ctx.strokeStyle = color;
        ctx.setLineDash(d.source === "face" ? [6, 4] : []);  // dashed = face-only track (body out of frame)
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.setLineDash([]);
        if (d.face_bbox) {
          const [a, b, c2, e] = [d.face_bbox[0] * f.width, d.face_bbox[1] * f.height, d.face_bbox[2] * f.width, d.face_bbox[3] * f.height];
          ctx.strokeStyle = d.person_id ? "#f59e0b" : "#a78bfa"; ctx.lineWidth = 1; ctx.strokeRect(a, b, c2 - a, e - b); ctx.lineWidth = 2;
        }
        const label = `#${d.track_id}${d.global_id ? " " + d.global_id : ""} ${d.action}${d.person_name ? " · " + d.person_name : ""}`;
        ctx.fillStyle = color; ctx.fillRect(x1, y1 - 18, ctx.measureText(label).width + 8, 18);
        ctx.fillStyle = "#000"; ctx.fillText(label, x1 + 4, y1 - 4);
        if (d.keypoints) {
          ctx.strokeStyle = "#38bdf8";
          for (const [a, b] of SKELETON) {
            const p = d.keypoints[a], q = d.keypoints[b];
            if (p[2] < 0.4 || q[2] < 0.4) continue;
            ctx.beginPath(); ctx.moveTo(p[0] * f.width, p[1] * f.height); ctx.lineTo(q[0] * f.width, q[1] * f.height); ctx.stroke();
          }
        }
      }
      setInfo({ people: f.detections.length, latency: f.latency_ms, recording: f.recording });
    };
    img.src = `data:image/jpeg;base64,${f.jpeg}`;
  }), [deviceId]);

  const toggleRec = () => send({ type: "record", device_id: deviceId, action: info.recording ? "stop" : "start" });

  return (
    <div className="tile">
      <div className="tile-head">
        <b>{name}</b>
        <span>{info.people} people · {info.latency} ms</span>
        {h && (
          <span className={`health ${h.tamper ? "stalled" : h.state}`} title={[
            `${h.fps_in} fps in, ${h.fps_proc} fps analysed`, `latency ${h.latency_ms ?? "-"} ms, model ${h.infer_ms ?? "-"} ms`,
            `${h.width}x${h.height}, ${h.kbps} kb/s, dropped ${h.dropped}, reconnects ${h.reconnects}`,
            h.problems.length ? `problems: ${h.problems.join(", ")}` : "", h.last_error ? `last error: ${h.last_error}` : ""].filter(Boolean).join("\n")}>
            {h.tamper ? `TAMPER: ${h.tamper}` : h.state}{h.low_light ? " · low light" : ""} · {h.fps_in}/{h.fps_proc} fps
          </span>
        )}
        {info.recording && <span className="rec">● REC</span>}
        {canOperate(user) && <button onClick={toggleRec}>{info.recording ? "Stop rec" : "Record"}</button>}
      </div>
      <canvas ref={canvas} />
    </div>
  );
}
