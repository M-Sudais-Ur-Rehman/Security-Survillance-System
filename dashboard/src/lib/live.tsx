// Single WebSocket to /ws/dashboard shared by all pages (docs/ARCHITECTURE.md section 4.3).
// State lives in a tiny external store so high-rate IMU/GPS messages only re-render the
// components that read that slice (useLive(selector)), not the whole app.
import { createContext, ReactNode, useContext, useEffect, useRef, useSyncExternalStore } from "react";
import { toast } from "sonner";
import { api, Device, EventRow, getToken, QueueCounts } from "./api";
import { getPrefs } from "./prefs";
import { playAlert } from "./sound";
import { SEV_RANK, titleCase } from "./utils";

export interface DetectionMsg {
  track_id: number; bbox: [number, number, number, number]; conf: number; action: string; action_conf?: number;
  person_id: number | null; person_name: string | null; keypoints?: [number, number, number][];
  /** "face" = face-only track (body out of frame); global_id = cross-camera identity */
  source?: "body" | "face"; global_id?: string | null; identity_name?: string | null; face_bbox?: [number, number, number, number]; face_quality?: number | null; face_score?: number;
}
export interface LabelingMsg { task: string; label: string; state: "countdown" | "recording" | "done"; remaining: number; count: number }
export interface FrameMsg {
  type: "frame"; device_id: number; ts: number; jpeg: string; width: number; height: number;
  detections: DetectionMsg[]; pairs?: { a: number; b: number; label: string }[]; recording: boolean; latency_ms: number; labeling?: LabelingMsg | null;
}
/** Live event normalised to the REST EventRow shape, plus the rule that fired. */
export type LiveEvent = EventRow & { rule?: string | null };
export interface ImuPoint {
  t: number; acc: number; gyro: number; state: string;
  ax?: number; ay?: number; az?: number; gx?: number; gy?: number; gz?: number;
  steps?: number; battery?: number; orientation?: { alpha: number; beta: number; gamma: number };
}
export interface GpsPoint { lat: number; lon: number; accuracy?: number; speed?: number | null; heading?: number | null; altitude?: number | null; t: number }
export interface FrameStats { people: number; latency: number; recording: boolean; fps: number; last: number; actions: string[]; labeling?: LabelingMsg | null }

export interface LiveState {
  connected: boolean;
  devices: Device[];
  devicesLoaded: boolean;
  online: Set<number>;
  gps: Record<number, GpsPoint[]>;
  imu: Record<number, ImuPoint[]>;
  events: LiveEvent[];
  frameStats: Record<number, FrameStats>;
  unseenAlerts: number;
  health: Record<number, CameraHealth>;
  links: Record<string, FusionLink>;
  fallChecks: Record<number, FallCheck>;
  sensorState: Record<number, Record<string, unknown>>;
  wearable: Record<number, WearableStatus>;
  /** server-side alert queue counters (badges, KPI tiles) */
  counts: QueueCounts | null;
  /** latest server copy of events changed by operators (assign / escalate / resolve), by id */
  updates: Record<number, EventRow>;
  /** bumps when an alert's case timeline changes, so open drawers reload it */
  activityRev: Record<number, number>;
}

/** Client-side navigation from outside React (toasts, notifications). */
export function go(path: string) {
  window.history.pushState({}, "", path);
  window.dispatchEvent(new PopStateEvent("popstate"));
}
/** wearable_status WS message (sensor thread): e.g. the phone page went to the background. */
export interface WearableStatus { device_id: number; imu_live?: boolean; visibility?: "visible" | "hidden"; reason?: string; errors?: Record<string, string> }
/** camera_health WS message (camera-reliability thread). */
export interface CameraHealth {
  device_id: number; state: "ok" | "degraded" | "stalled" | "offline"; kind?: string; problems?: string[];
  fps_in?: number; fps_proc?: number; target_fps?: number; kbps?: number; latency_ms?: number; net_latency_ms?: number; infer_ms?: number; rtt_ms?: number;
  frames_in?: number; frames_processed?: number; dropped?: number; decode_errors?: number; reconnects?: number; last_error?: string | null;
  last_frame_age_s?: number | null; uptime_s?: number; width?: number; height?: number; brightness?: number; sharpness?: number; low_light?: boolean; enhanced?: boolean;
  name?: string; timings_ms?: Record<string, number>; t?: number;
  tamper?: "covered" | "defocused" | "moved" | null;
}
/** fusion_link WS message (sensor thread): a wearable matched to a camera track. */
export interface FusionLink { wearable_id: number; camera_id: number; track_id: number; person_id: number | null; score: number; method: string; linked: boolean }
export interface FallCheck { device_id: number; event_id: number; deadline_ts: number; result?: boolean }

const MAX_IMU = 240;
const MAX_GPS = 1000;
const IMU_FLUSH_MS = 200;

type Listener = () => void;
class LiveStore {
  state: LiveState = {
    connected: false, devices: [], devicesLoaded: false, online: new Set(), gps: {}, imu: {}, events: [], frameStats: {}, unseenAlerts: 0,
    health: {}, links: {}, fallChecks: {}, sensorState: {}, wearable: {}, counts: null, updates: {}, activityRev: {},
  };
  private countsTimer = 0;
  /** Re-read the queue counters soon (debounced: alerts can arrive in bursts). */
  refreshCounts = (delay = 400) => {
    clearTimeout(this.countsTimer);
    this.countsTimer = window.setTimeout(async () => {
      try { this.set({ counts: await api<QueueCounts>("/api/events/counts") }); } catch { /* offline */ }
    }, delay);
  };
  /** Apply a server copy of an event (from an API response or an event_update broadcast). */
  applyUpdate = (e: EventRow) => {
    this.set({
      updates: { ...this.state.updates, [e.id]: e },
      events: this.state.events.map((x) => (x.id === e.id ? { ...x, ...e } : x)),
    });
    this.refreshCounts();
  };
  listeners = new Set<Listener>();
  frameSubs = new Map<number, Set<(f: FrameMsg) => void>>();
  ws: WebSocket | null = null;
  private pending = false;
  private fpsWindow = new Map<number, number[]>();
  latencyHist = new Map<number, { t: number; latency: number; fps: number; infer: number }[]>();

  subscribe = (l: Listener) => { this.listeners.add(l); return () => { this.listeners.delete(l); }; };
  set(patch: Partial<LiveState>) {
    this.state = { ...this.state, ...patch };
    // Coalesce bursts of WS messages into one render per animation frame.
    if (!this.pending) {
      this.pending = true;
      requestAnimationFrame(() => { this.pending = false; this.listeners.forEach((l) => l()); });
    }
  }

  async refreshDevices() {
    try {
      const devices = await api<Device[]>("/api/devices");
      const online = new Set(this.state.online);
      devices.forEach((d) => d.online && online.add(d.id));
      this.set({ devices, devicesLoaded: true, online });
    } catch { /* offline: keep last list */ }
  }

  /** Seed the live feed with recent history so badges/counters are right straight after login or reload. */
  async loadRecentEvents() {
    try {
      const since = new Date(Date.now() - 24 * 3600e3).toISOString();
      const rows = await api<EventRow[]>(`/api/events?since=${encodeURIComponent(since)}&limit=300`);
      const known = new Set(this.state.events.map((e) => e.id));
      const events = [...this.state.events, ...rows.filter((r) => !known.has(r.id))]
        .sort((a, b) => b.id - a.id).slice(0, 300);
      this.set({ events });
    } catch { /* ignore */ }
  }

  ingestEvent(raw: Record<string, unknown>, isAlert: boolean) {
    const e: LiveEvent = {
      id: raw.id as number, ts: raw.ts as string, device_id: (raw.device_id as number) ?? null,
      category: raw.category as string, type: (raw.event_type ?? raw.type) as string, severity: raw.severity as string,
      track_id: (raw.track_id as number) ?? null, person_id: (raw.person_id as number) ?? null,
      confidence: (raw.confidence as number) ?? null, lat: (raw.lat as number) ?? null, lon: (raw.lon as number) ?? null,
      data: (raw.data as LiveEvent["data"]) || {}, snapshot_path: (raw.snapshot_path as string) ?? "live",
      recording_id: (raw.recording_id as number) ?? null, alert: isAlert, acknowledged_at: null, rule: (raw.rule as string) ?? null,
    };
    this.set({ events: [e, ...this.state.events.filter((x) => x.id !== e.id)].slice(0, 300), unseenAlerts: this.state.unseenAlerts + (isAlert ? 1 : 0) });
    if (isAlert) { this.notify(e); this.refreshCounts(); }
  }

  notify(e: LiveEvent) {
    const prefs = getPrefs();
    const rank = SEV_RANK[e.severity] ?? 0;
    const dev = this.state.devices.find((d) => d.id === e.device_id)?.name ?? `Device ${e.device_id}`;
    const title = `${titleCase(e.type)}${e.data?.name ? ` · ${e.data.name}` : ""}`;
    const body = `${dev} · ${titleCase(e.category)}${e.rule ? ` · rule "${e.rule}"` : ""}`;
    if (rank >= (SEV_RANK[prefs.toastMinSeverity] ?? 1)) {
      const fn = rank >= 3 ? toast.error : rank >= 2 ? toast.warning : toast.info;
      fn(title, { description: body, duration: rank >= 3 ? 12000 : 6000, action: { label: "View", onClick: () => go(`/alerts?event=${e.id}`) } });
    }
    if (prefs.sound && rank >= (SEV_RANK[prefs.soundMinSeverity] ?? 2)) playAlert(e.severity);
    if (prefs.desktopNotifications && document.hidden && "Notification" in window && Notification.permission === "granted") {
      new Notification(`ALERT: ${title}`, { body: `${body} · ${e.severity}`, tag: `ev-${e.id}` });
    }
  }

  handle(m: Record<string, any>) { // eslint-disable-line @typescript-eslint/no-explicit-any
    const s = this.state;
    switch (m.type) {
      case "hello":
        this.set({ online: new Set(m.online_devices) });
        this.refreshDevices();
        break;
      case "frame": {
        const id = m.device_id as number;
        this.frameSubs.get(id)?.forEach((cb) => cb(m as FrameMsg));
        const now = performance.now();
        const win = (this.fpsWindow.get(id) || []).filter((t) => now - t < 3000);
        win.push(now);
        this.fpsWindow.set(id, win);
        this.frameMeta(m, +(win.length / 3).toFixed(1));
        break;
      }
      case "frame_meta": // camera not shown on this page: counters only, no picture
        if (!this.frameSubs.get(m.device_id)?.size) this.frameMeta(m, m.fps ?? 0);
        break;
      case "device_status": {
        const online = new Set(s.online);
        if (m.online) online.add(m.device_id); else online.delete(m.device_id);
        this.set({ online });
        if (!s.devices.some((d) => d.id === m.device_id)) this.refreshDevices();
        if (m.online) toast.success(`${m.name ?? "Device " + m.device_id} connected`, { duration: 3000 });
        else toast(`${m.name ?? "Device " + m.device_id} went offline`, { duration: 4000 });
        break;
      }
      case "devices_changed":
        this.refreshDevices();
        break;
      case "gps": {
        const p: GpsPoint = { lat: m.lat, lon: m.lon, accuracy: m.accuracy, speed: m.speed, heading: m.heading, altitude: m.altitude, t: Date.now() };
        const devices = s.devices.map((d) => (d.id === m.device_id ? { ...d, last_lat: m.lat, last_lon: m.lon } : d));
        this.set({ gps: { ...s.gps, [m.device_id]: [...(s.gps[m.device_id] || []), p].slice(-MAX_GPS) }, devices });
        break;
      }
      case "imu": {
        const { type: _t, device_id, ...rest } = m;
        this.pushImu(device_id, { t: Date.now(), ...rest } as ImuPoint);
        break;
      }
      case "event":
      case "alert":
        this.ingestEvent(m.event, m.type === "alert");
        break;
      case "wearable_status":
        this.set({ wearable: { ...s.wearable, [m.device_id]: { ...(s.wearable[m.device_id] || {}), ...m } as WearableStatus } });
        break;
      case "camera_health":
        this.set({ health: { ...s.health, [m.device_id]: { ...(m as CameraHealth), t: Date.now() } } });
        { // keep a short latency history per camera for sparklines
          const h = this.latencyHist.get(m.device_id) || [];
          h.push({ t: Date.now(), latency: m.latency_ms ?? 0, fps: m.fps_proc ?? m.fps_in ?? 0, infer: m.infer_ms ?? 0 });
          this.latencyHist.set(m.device_id, h.slice(-120));
        }
        break;
      case "fusion_link": {
        const key = `${m.wearable_id}`;
        const links = { ...s.links };
        if (m.linked) links[key] = m as FusionLink; else delete links[key];
        this.set({ links });
        break;
      }
      case "fall_check":
        this.set({ fallChecks: { ...s.fallChecks, [m.device_id]: m as FallCheck } });
        toast.error(`Possible fall on ${this.state.devices.find((d) => d.id === m.device_id)?.name ?? "device " + m.device_id}`, { description: "Waiting for the wearer to respond…", duration: 10000 });
        if (getPrefs().sound) playAlert("critical");
        break;
      case "fall_check_result":
        this.set({ fallChecks: { ...s.fallChecks, [m.device_id]: { ...(s.fallChecks[m.device_id] || { device_id: m.device_id, event_id: m.event_id, deadline_ts: 0 }), result: m.ok } } });
        if (m.ok) toast.success("Wearer responded: OK", { duration: 5000 });
        break;
      case "event_ack":
        this.set({ events: s.events.map((e) => (e.id === m.event_id ? { ...e, acknowledged_at: m.acknowledged_at, case_status: e.case_status && e.case_status !== "new" ? e.case_status : "acknowledged" } : e)) });
        this.refreshCounts();
        break;
      case "event_update":
        this.applyUpdate(m.event as EventRow);
        this.set({ activityRev: { ...this.state.activityRev, [m.event.id]: (this.state.activityRev[m.event.id] ?? 0) + 1 } });
        break;
      case "event_activity":
        this.set({ activityRev: { ...s.activityRev, [m.event_id]: (s.activityRev[m.event_id] ?? 0) + 1 } });
        break;
    }
  }

  /** People / actions / recording state of a camera, published ~2x/s so the overview doesn't re-render per frame. */
  private frameMeta(m: Record<string, any>, fps: number) { // eslint-disable-line @typescript-eslint/no-explicit-any
    const s = this.state, id = m.device_id as number, now = performance.now();
    const prev = s.frameStats[id];
    if (!prev || now - prev.last > 500 || prev.recording !== m.recording || !!prev.labeling !== !!m.labeling) {
      const actions = [...new Set((m.detections as DetectionMsg[]).map((d) => d.action).filter(Boolean))];
      this.set({ frameStats: { ...s.frameStats, [id]: { people: m.detections.length, latency: m.latency_ms, recording: m.recording, fps, last: now, actions, labeling: m.labeling } } });
    }
    if (!s.online.has(id)) this.set({ online: new Set([...s.online, id]) });
  }

  /** Tell the server which cameras' video this tab shows, so it doesn't stream pictures nobody sees
   *  (pages without video, a background tab). Debounced: tiles mount and unmount in bursts. */
  private frameSyncTimer = 0;
  private lastFrameSync = "";
  syncFrames = () => {
    clearTimeout(this.frameSyncTimer);
    this.frameSyncTimer = window.setTimeout(() => {
      const ids = document.hidden ? [] : [...this.frameSubs].filter(([, subs]) => subs.size > 0).map(([id]) => id).sort((a, b) => a - b);
      const key = JSON.stringify(ids);
      if (key !== this.lastFrameSync && this.send({ type: "frames", device_ids: ids })) this.lastFrameSync = key;
    }, 120);
  };

  /** IMU arrives at 20-60 Hz per wearable; charts only need a few updates a second. */
  private imuBuf: Record<number, ImuPoint[]> = {};
  private imuTimer = 0;
  private pushImu(id: number, p: ImuPoint) {
    (this.imuBuf[id] ||= []).push(p);
    if (this.imuTimer) return;
    this.imuTimer = window.setTimeout(() => {
      this.imuTimer = 0;
      const imu = { ...this.state.imu };
      for (const [k, pts] of Object.entries(this.imuBuf)) imu[+k] = [...(imu[+k] || []), ...pts].slice(-MAX_IMU);
      this.imuBuf = {};
      this.set({ imu });
    }, IMU_FLUSH_MS);
  }

  connect() {
    let closed = false;
    let timer: number;
    let backoff = 1000;
    const open = () => {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${location.host}/ws/dashboard?token=${getToken()}`);
      this.ws = ws;
      ws.onopen = () => { backoff = 1000; this.lastFrameSync = ""; this.set({ connected: true }); this.syncFrames(); };
      ws.onclose = () => {
        this.set({ connected: false });
        if (!closed) { timer = window.setTimeout(open, backoff); backoff = Math.min(backoff * 2, 15000); }
      };
      ws.onmessage = (e) => { try { this.handle(JSON.parse(e.data)); } catch (err) { console.warn("bad ws message", err); } };
    };
    open();
    this.refreshDevices();
    this.loadRecentEvents();
    this.refreshCounts(0);
    const poll = window.setInterval(() => this.refreshCounts(0), 20000);
    document.addEventListener("visibilitychange", this.syncFrames);
    return () => { closed = true; clearTimeout(timer); clearInterval(poll); document.removeEventListener("visibilitychange", this.syncFrames); this.ws?.close(); };
  }

  onFrame = (id: number, cb: (f: FrameMsg) => void) => {
    if (!this.frameSubs.has(id)) this.frameSubs.set(id, new Set());
    this.frameSubs.get(id)!.add(cb);
    this.syncFrames();
    return () => { this.frameSubs.get(id)?.delete(cb); this.syncFrames(); };
  };
  send = (msg: object) => { if (this.ws?.readyState === 1) { this.ws.send(JSON.stringify(msg)); return true; } return false; };
  markAlertsSeen = () => this.set({ unseenAlerts: 0 });
  ackLocal = (id: number) => { this.set({ events: this.state.events.map((e) => (e.id === id ? { ...e, acknowledged_at: new Date().toISOString() } : e)) }); this.refreshCounts(); };
}

const Ctx = createContext<LiveStore>(null!);

export function LiveProvider({ children }: { children: ReactNode }) {
  const store = useRef<LiveStore>();
  if (!store.current) store.current = new LiveStore();
  useEffect(() => store.current!.connect(), []);
  return <Ctx.Provider value={store.current}>{children}</Ctx.Provider>;
}

/** Read a slice of live state. Re-renders only when the selected value changes identity. */
export function useLive<T>(selector: (s: LiveState) => T): T {
  const store = useContext(Ctx);
  return useSyncExternalStore(store.subscribe, () => selector(store.state));
}
export const useLiveStore = () => useContext(Ctx);
