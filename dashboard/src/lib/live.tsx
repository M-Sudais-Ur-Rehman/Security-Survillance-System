// Single WebSocket to /ws/dashboard shared by all pages (docs/ARCHITECTURE.md section 4.3).
import { createContext, ReactNode, useContext, useEffect, useRef, useState } from "react";
import { getToken } from "./api";

export interface DetectionMsg {
  track_id: number; bbox: [number, number, number, number]; conf: number; action: string;
  person_id: number | null; person_name: string | null; keypoints?: [number, number, number][];
  source?: "body" | "face"; global_id?: string | null; face_bbox?: [number, number, number, number]; face_quality?: number | null; face_score?: number;
}
export interface FrameMsg { type: "frame"; device_id: number; ts: number; jpeg: string; width: number; height: number; detections: DetectionMsg[]; recording: boolean; latency_ms: number; det_age_ms?: number }
// Broadcast ~1/s per camera by the backend (app/camera/stats.py)
export interface CameraHealth {
  type: "camera_health"; device_id: number; name?: string; kind: string; state: "ok" | "degraded" | "stalled" | "offline"; problems: string[];
  fps_in: number; fps_proc: number; target_fps: number; kbps: number; latency_ms: number | null; infer_ms: number | null; rtt_ms: number | null;
  dropped: number; reconnects: number; last_error: string | null; width: number; height: number; brightness: number | null; low_light: boolean;
  tamper?: "covered" | "defocused" | "moved" | null;
}
export interface LiveEvent {
  id: number; ts: string; device_id: number; category: string; event_type: string; severity: string;
  track_id: number | null; person_id: number | null; confidence: number | null; lat: number | null; lon: number | null;
  data: Record<string, unknown>; rule: string | null; recording_id: number | null; alert: boolean;
}
export interface ImuPoint { t: number; acc: number; gyro: number; state: string }
export interface GpsPoint { lat: number; lon: number; accuracy?: number; t: number }

interface LiveCtx {
  connected: boolean;
  online: Set<number>;
  gps: Record<number, GpsPoint[]>;
  imu: Record<number, ImuPoint[]>;
  events: LiveEvent[];
  health: Record<number, CameraHealth>;
  onFrame: (deviceId: number, cb: (f: FrameMsg) => void) => () => void;
  send: (msg: object) => void;
}
const Ctx = createContext<LiveCtx>(null!);
const MAX_POINTS = 150;

export function LiveProvider({ children }: { children: ReactNode }) {
  const [connected, setConnected] = useState(false);
  const [online, setOnline] = useState<Set<number>>(new Set());
  const [gps, setGps] = useState<Record<number, GpsPoint[]>>({});
  const [imu, setImu] = useState<Record<number, ImuPoint[]>>({});
  const [events, setEvents] = useState<LiveEvent[]>([]);
  const [health, setHealth] = useState<Record<number, CameraHealth>>({});
  const frameSubs = useRef(new Map<number, Set<(f: FrameMsg) => void>>());
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    let closed = false;
    let timer: number;
    function connect() {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${location.host}/ws/dashboard?token=${getToken()}`);
      wsRef.current = ws;
      ws.onopen = () => setConnected(true);
      ws.onclose = () => { setConnected(false); if (!closed) timer = window.setTimeout(connect, 2000); };
      ws.onmessage = (e) => {
        const m = JSON.parse(e.data);
        switch (m.type) {
          case "hello": setOnline(new Set(m.online_devices)); break;
          case "frame": frameSubs.current.get(m.device_id)?.forEach((cb) => cb(m)); break;
          case "camera_health": setHealth((h) => ({ ...h, [m.device_id]: m })); break;
          case "device_status":
            setOnline((s) => { const n = new Set(s); m.online ? n.add(m.device_id) : n.delete(m.device_id); return n; });
            break;
          case "gps":
            setGps((g) => ({ ...g, [m.device_id]: [...(g[m.device_id] || []), { lat: m.lat, lon: m.lon, accuracy: m.accuracy, t: Date.now() }].slice(-500) }));
            break;
          case "imu":
            setImu((d) => ({ ...d, [m.device_id]: [...(d[m.device_id] || []), { t: Date.now(), acc: m.acc, gyro: m.gyro, state: m.state }].slice(-MAX_POINTS) }));
            break;
          case "event":
          case "alert":
            setEvents((ev) => [{ ...m.event, alert: m.type === "alert" }, ...ev].slice(0, 200));
            if (m.type === "alert" && Notification?.permission === "granted") {
              new Notification(`ALERT: ${m.event.event_type}`, { body: `Device ${m.event.device_id} · ${m.event.severity}` });
            }
            break;
        }
      };
    }
    connect();
    if ("Notification" in window && Notification.permission === "default") Notification.requestPermission();
    return () => { closed = true; clearTimeout(timer); wsRef.current?.close(); };
  }, []);

  const onFrame = (id: number, cb: (f: FrameMsg) => void) => {
    if (!frameSubs.current.has(id)) frameSubs.current.set(id, new Set());
    frameSubs.current.get(id)!.add(cb);
    return () => { frameSubs.current.get(id)!.delete(cb); };
  };
  const send = (msg: object) => wsRef.current?.readyState === 1 && wsRef.current.send(JSON.stringify(msg));

  return <Ctx.Provider value={{ connected, online, gps, imu, events, health, onFrame, send }}>{children}</Ctx.Provider>;
}

export const useLive = () => useContext(Ctx);
