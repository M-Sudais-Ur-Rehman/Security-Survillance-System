// Backend-free demo: fakes the REST API (fetch), the dashboard WebSocket and media URLs with realistic sample data.
import { Actor, bbox, drawBackground, drawOsd, drawPerson, keypoints, SceneKind } from "./scene";

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
const C: [number, number] = [33.6844, 73.0479];
const now = () => Date.now();
const iso = (t: number) => new Date(t).toISOString();
const rnd = (a: number, b: number) => a + Math.random() * (b - a);
const pick = <T,>(a: T[]) => a[Math.floor(Math.random() * a.length)];
const off = (dLat: number, dLon: number): [number, number] => [C[0] + dLat, C[1] + dLon];

// ---------- static data ----------
const DEV: Any[] = [
  { id: 1, name: "Main Gate", kind: "rtsp", role: "camera", source: "rtsp://10.0.0.21/stream1", pos: off(0.0012, -0.0021) },
  { id: 2, name: "Reception Lobby", kind: "rtsp", role: "camera", source: "rtsp://10.0.0.22/stream1", pos: off(0.0004, 0.0002) },
  { id: 3, name: "Parking Lot North", kind: "rtsp", role: "camera", source: "rtsp://10.0.0.23/stream1", pos: off(0.0021, 0.0009) },
  { id: 4, name: "Corridor B (phone)", kind: "phone", role: "camera", source: null, pos: off(-0.0006, 0.0011) },
  { id: 5, name: "Guard Ali – Phone", kind: "phone", role: "wearable", source: null, pos: off(0.001, -0.001) },
  { id: 6, name: "Guard Hamza – Wristband", kind: "esp32", role: "wearable", source: null, pos: off(-0.001, 0.001) },
  { id: 7, name: "Supervisor Sara – Phone", kind: "phone", role: "wearable", source: null, pos: off(0.0002, 0.0024) },
];
const DEVICES = DEV.map((d) => ({ id: d.id, name: d.name, token: "demo-" + d.id, last_seen: iso(now()), last_lat: d.pos[0], last_lon: d.pos[1], online: true, privacy_masks: d.id === 2 ? [[[0.4, 0.06], [0.6, 0.06], [0.6, 0.28], [0.4, 0.28]]] : null, blur_faces: "off", kind: d.kind, role: d.role, source: d.source, enabled: true }));
const PERSONS = [
  { id: 1, name: "Usman Tariq", category: "staff", notes: "Facilities manager", face_count: 6 },
  { id: 2, name: "Ayesha Khan", category: "staff", notes: "Reception", face_count: 5 },
  { id: 3, name: "Bilal Ahmed", category: "vip", notes: "Director", face_count: 4 },
  { id: 4, name: "Unknown #A17", category: "watchlist", notes: "Seen loitering at gate on 3 nights", face_count: 3 },
  { id: 5, name: "Ali Raza", category: "staff", notes: "Security guard – wears phone sensor", face_count: 7 },
  { id: 6, name: "Hamza Malik", category: "staff", notes: "Security guard – wristband", face_count: 5 },
];
const ROUTES = [
  { id: 1, name: "Perimeter patrol", polyline: [off(0.0025, -0.0028), off(0.0025, 0.0028), off(-0.0018, 0.0028), off(-0.0018, -0.0028), off(0.0025, -0.0028)], corridor_m: 25, enabled: true },
  { id: 2, name: "Inner block loop", polyline: [off(0.0008, -0.0012), off(0.0008, 0.0014), off(-0.0009, 0.0014), off(-0.0009, -0.0012), off(0.0008, -0.0012)], corridor_m: 15, enabled: true },
];
const FENCES = [
  { id: 1, name: "Server room (restricted)", polygon: [off(-0.0003, -0.0004), off(-0.0003, 0.0002), off(-0.0008, 0.0002), off(-0.0008, -0.0004)], mode: "inside" },
  { id: 2, name: "Campus boundary", polygon: [off(0.0032, -0.0036), off(0.0032, 0.0036), off(-0.0026, 0.0036), off(-0.0026, -0.0036)], mode: "outside" },
];
const RULES = [
  { id: 1, name: "Fall detected", kind: "action", target: "falling", device_id: null, severity: "critical", record_clip: true, enabled: true },
  { id: 2, name: "Fight / pushing", kind: "interaction", target: "fighting", device_id: null, severity: "critical", record_clip: true, enabled: true },
  { id: 3, name: "Loitering at gate", kind: "action", target: "loitering", device_id: 1, severity: "medium", record_clip: false, enabled: true },
  { id: 4, name: "Watchlist face", kind: "person", target: "watchlist", device_id: null, severity: "high", record_clip: true, enabled: true },
  { id: 5, name: "Restricted zone entry", kind: "geofence", target: "1", device_id: null, severity: "high", record_clip: false, enabled: true },
  { id: 6, name: "Wearable fall (IMU)", kind: "imu", target: "fall", device_id: null, severity: "critical", record_clip: false, enabled: true },
];
const USERS = [
  { id: 1, username: "admin", role: "admin", is_active: true },
  { id: 2, username: "operator1", role: "operator", is_active: true },
  { id: 3, username: "night_shift", role: "operator", is_active: true },
  { id: 4, username: "auditor", role: "viewer", is_active: true },
];

// ---------- event history ----------
const TEMPLATES: [string, string, string, number[] | null, boolean][] = [
  // category, type, severity, devices, alert
  ["action", "falling", "critical", [3, 4], true],
  ["interaction", "fighting", "critical", [4, 2], true],
  ["interaction", "pushing", "high", [4], true],
  ["action", "loitering", "medium", [1, 3], true],
  ["identity", "watchlist_match", "high", [1, 2], true],
  ["identity", "known_person", "low", [1, 2], false],
  ["action", "running", "medium", [1, 3, 4], false],
  ["geofence", "zone_enter", "high", [5, 6, 7], true],
  ["imu", "fall", "critical", [5, 6], true],
  ["imu", "running", "low", [5, 6, 7], false],
  ["action", "hands_up", "high", [2, 4], true],
  ["anomaly", "crowd_forming", "medium", [2], false],
  ["anomaly", "camera_tamper", "high", [3], true],
  ["fusion", "wearer_linked", "low", [4, 1], false],
  ["interaction", "handshake", "low", [2], false],
];
let nextId = 1;
const EVENTS: Any[] = [];
const RECS: Any[] = [];
function mkEvent(t: number, tpl = pick(TEMPLATES), devId?: number, extra: Any = {}) {
  const [category, type, severity, devs, alert] = tpl;
  const device_id = devId ?? pick(devs ?? [1]);
  const d = DEV.find((x) => x.id === device_id)!;
  const person = category === "identity" ? (type === "watchlist_match" ? PERSONS[3] : pick(PERSONS.slice(0, 3))) : null;
  const e = {
    id: nextId++, ts: iso(t), device_id, category, type, severity, track_id: Math.floor(rnd(1, 90)), person_id: person?.id ?? null,
    confidence: +rnd(0.71, 0.97).toFixed(2), lat: d.pos[0] + rnd(-2e-4, 2e-4), lon: d.pos[1] + rnd(-2e-4, 2e-4),
    data: { ...(person ? { name: person.name } : {}), task: category === "interaction" ? "interaction" : "action", ...extra },
    snapshot_path: d.role === "camera" ? "snap.jpg" : null, recording_id: null as number | null, alert,
    acknowledged_at: alert && (now() - t > 3 * 3600e3 ? Math.random() < 0.97 : Math.random() < 0.4) ? iso(t + rnd(20e3, 300e3)) : null,
  };
  if (alert && d.role === "camera" && RULES.some((r) => r.record_clip && r.target === type)) {
    const r = { id: RECS.length + 1, device_id, started_at: iso(t - 5000), ended_at: iso(t + rnd(15e3, 40e3)), trigger: type, frames: Math.floor(rnd(180, 520)) };
    RECS.unshift(r); e.recording_id = r.id;
  }
  return e;
}
(function seed() {
  const start = now() - 30 * 86400e3;
  const ts: number[] = [];
  for (let t = start; t < now() - 60e3; ) {
    const h = new Date(t).getHours();
    const busy = h >= 8 && h <= 19 ? 1 : h >= 22 || h <= 4 ? 0.55 : 0.35;
    const recent = t > now() - 86400e3 ? 3 : 1;
    t += rnd(20, 90) * 60e3 / (busy * recent);
    ts.push(t);
  }
  ts.filter((t) => t < now() - 60e3).forEach((t) => EVENTS.unshift(mkEvent(t)));
  for (let i = 0; i < 8; i++) { const st = now() - rnd(1, 48) * 3600e3; RECS.push({ id: RECS.length + 1, device_id: pick([1, 2, 3]), started_at: iso(st), ended_at: iso(st + rnd(60, 300) * 1000), trigger: "manual", frames: 600 }); }
  RECS.sort((a, b) => b.started_at.localeCompare(a.started_at));
})();

// ---------- media ----------
const SCENES: Record<number, SceneKind> = { 1: "gate", 2: "lobby", 3: "parking", 4: "corridor" };
export const SCENES_EXPORT = SCENES;
function stillFrame(devId: number, w = 640, h = 360, actors?: Actor[]) {
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const ctx = c.getContext("2d")!;
  drawBackground(ctx, w, h, SCENES[devId] ?? "lobby");
  (actors ?? sceneActors(devId, Math.random() * 40)).forEach((a) => drawPerson(ctx, keypoints(a, 0), w, h, a.color));
  drawOsd(ctx, w, `CAM ${String(devId).padStart(2, "0")}`);
  return c.toDataURL("image/jpeg", 0.8);
}
function face(p: Any) {
  const c = document.createElement("canvas"); c.width = c.height = 160; const x = c.getContext("2d")!;
  const hue = (p.id * 67) % 360;
  x.fillStyle = `hsl(${hue} 25% 22%)`; x.fillRect(0, 0, 160, 160);
  x.fillStyle = `hsl(${hue} 30% 35%)`; x.beginPath(); x.ellipse(80, 170, 62, 50, 0, 0, Math.PI * 2); x.fill();
  x.fillStyle = ["#c08a64", "#a8714f", "#d4a27a"][p.id % 3]; x.beginPath(); x.ellipse(80, 72, 34, 42, 0, 0, Math.PI * 2); x.fill();
  x.fillStyle = "#1c1917"; x.beginPath(); x.ellipse(80, 44, 36, 20, 0, Math.PI, 0); x.fill();
  x.fillStyle = "#1c1917"; x.fillRect(66, 68, 6, 4); x.fillRect(88, 68, 6, 4);
  return c.toDataURL("image/jpeg", 0.85);
}
const cache = new Map<string, string>();
function mediaUrl(path: string): string | null {
  let m = path.match(/\/api\/events\/(\d+)\/snapshot/);
  if (m) { const e = EVENTS.find((x) => x.id === +m![1]); const k = "s" + m[1]; if (!cache.has(k)) cache.set(k, stillFrame(e?.device_id && e.device_id <= 4 ? e.device_id : 2)); return cache.get(k)!; }
  m = path.match(/\/api\/persons\/(\d+)\/photo/);
  if (m) { const p = PERSONS.find((x) => x.id === +m![1]) ?? PERSONS[0]; const k = "p" + p.id; if (!cache.has(k)) cache.set(k, face(p)); return cache.get(k)!; }
  m = path.match(/\/api\/devices\/(\d+)\/snapshot/);
  if (m) return stillFrame(+m[1]);
  m = path.match(/\/api\/recordings\/(\d+)\/video/);
  if (m) { const r = RECS.find((x) => x.id === +m![1]); return `./clips/cam${r && r.device_id <= 4 ? r.device_id : 2}.mp4`; }
  return null;
}
(window as Any).__demoAuthUrl = mediaUrl;

// ---------- REST ----------
function summary(qs: URLSearchParams) {
  const since = qs.get("since") ? Date.parse(qs.get("since")!) : now() - 7 * 86400e3;
  const until = qs.get("until") ? Date.parse(qs.get("until")!) : now();
  const rows = EVENTS.filter((e) => { const t = Date.parse(e.ts); return t >= since && t <= until; });
  const days = new Map<string, { day: string; events: number; alerts: number }>();
  for (let t = since; t <= until; t += 86400e3) { const k = iso(t).slice(0, 10); days.set(k, { day: k, events: 0, alerts: 0 }); }
  const heat = Array.from({ length: 7 }, () => Array(24).fill(0));
  const byType = new Map<string, Any>(); const byCat: Any = {}; const bySev: Any = {}; const byDev = new Map<number, Any>();
  const ack = rows.filter((e) => e.alert && e.acknowledged_at);
  for (const e of rows) {
    const d = new Date(e.ts); const k = e.ts.slice(0, 10);
    const day = days.get(k) ?? { day: k, events: 0, alerts: 0 }; day.events++; if (e.alert) day.alerts++; days.set(k, day);
    heat[(d.getDay() + 6) % 7][d.getHours()]++;
    const tk = e.category + "/" + e.type; byType.set(tk, { category: e.category, type: e.type, count: (byType.get(tk)?.count ?? 0) + 1 });
    byCat[e.category] = (byCat[e.category] ?? 0) + 1; bySev[e.severity] = (bySev[e.severity] ?? 0) + 1;
    const bd = byDev.get(e.device_id) ?? { device_id: e.device_id, name: DEV.find((x) => x.id === e.device_id)?.name, events: 0, alerts: 0, acked: 0, critical: 0 };
    bd.events++; if (e.alert) bd.alerts++; if (e.acknowledged_at) bd.acked++; if (e.severity === "critical") bd.critical++; byDev.set(e.device_id, bd);
  }
  const ttas = ack.map((e) => (Date.parse(e.acknowledged_at) - Date.parse(e.ts)) / 1000).sort((a, b) => a - b);
  const alerts = rows.filter((e) => e.alert).length;
  return {
    since: iso(since), until: iso(until),
    totals: { events: rows.length, alerts, acknowledged: ack.length, ack_rate: alerts ? ack.length / alerts : null, mtta_seconds: ttas.length ? ttas.reduce((a, b) => a + b, 0) / ttas.length : null, median_tta_seconds: ttas[Math.floor(ttas.length / 2)] ?? null, recordings: RECS.length, recorded_seconds: RECS.length * 31 },
    by_day: [...days.values()].sort((a, b) => a.day.localeCompare(b.day)), heatmap: heat,
    by_type: [...byType.values()].sort((a, b) => b.count - a.count), by_category: byCat, by_severity: bySev,
    by_device: [...byDev.values()], points: rows.filter((e) => e.lat).map((e) => [e.lat, e.lon, e.severity, e.alert]),
  };
}
function track(id: number, limit: number) {
  const pts: Any[] = []; const r = id === 6 ? ROUTES[1] : ROUTES[0];
  for (let i = limit; i > 0; i -= 4) { const t = now() - i * 2000; const [lat, lon] = along(r.polyline, ((t / 1000) % 900) / 900); pts.push({ ts: iso(t), lat, lon, acc: rnd(9, 11), gyro: rnd(0, 1), state: "walking" }); }
  return pts;
}
const ACTION_MODELS = (task: string) => ({
  active: 4, versions: [
    { version: 4, arch: "st-gcn-lite", created_at: iso(now() - 2 * 86400e3), promoted: true, decision: "promoted: +3.1 macro-F1", n_train: task === "action" ? 18420 : 6230, holdout: { macro_f1: task === "action" ? 0.874 : 0.812, accuracy: task === "action" ? 0.913 : 0.861, per_class: task === "action" ? { walking: 0.97, standing: 0.95, running: 0.92, sitting: 0.9, falling: 0.88, lying: 0.91, punching: 0.79, hands_up: 0.85, loitering: 0.77 } : { none: 0.94, talking: 0.85, handshake: 0.83, pushing: 0.76, fighting: 0.8, hugging: 0.81 } } },
    { version: 3, arch: "st-gcn-lite", created_at: iso(now() - 6 * 86400e3), promoted: false, decision: "superseded", n_train: 15110, holdout: { macro_f1: 0.843, accuracy: 0.895 } },
    { version: 2, arch: "mlp-pose", created_at: iso(now() - 11 * 86400e3), promoted: false, decision: "superseded", n_train: 9800, holdout: { macro_f1: 0.781, accuracy: 0.851 } },
  ],
});
function route(method: string, url: URL, body: Any): [number, Any] {
  const p = url.pathname, q = url.searchParams;
  if (p === "/api/auth/login") return [200, { access_token: "demo-token", user: { ...USERS[0], username: (body instanceof URLSearchParams && body.get("username")) || "admin" } }];
  if (p === "/api/auth/me") return [200, { ...USERS[0], username: localStorage.getItem("lastUser") || "admin" }];
  if (method !== "GET") {
    const ack = p.match(/\/api\/events\/(\d+)\/ack/);
    if (ack) { const e = EVENTS.find((x) => x.id === +ack[1]); if (e) e.acknowledged_at = iso(now()); return [200, { ok: true, acknowledged_at: iso(now()) }]; }
    if (p === "/api/devices/test-source") return [200, { ok: true, width: 1280, height: 720, fps: 15, codec: "h264", preview: stillFrame(1) }];
    if (p === "/api/devices/probe-usb") return [200, [{ index: 0, source: "usb:0", width: 1280, height: 720 }]];
    if (p.includes("/retrain")) return [200, { ok: true, message: "Training started (demo)" }];
    return [200, { ok: true, ...(typeof body === "object" && !(body instanceof URLSearchParams) && !(body instanceof FormData) ? body : {}), id: 100 + Math.floor(Math.random() * 900) }];
  }
  if (p === "/api/devices") return [200, DEVICES];
  if (p === "/api/events") {
    let rows = EVENTS;
    if (q.get("since")) rows = rows.filter((e) => e.ts >= q.get("since")!);
    if (q.get("until")) rows = rows.filter((e) => e.ts <= q.get("until")!);
    if (q.get("alert") === "true") rows = rows.filter((e) => e.alert);
    if (q.get("device_id")) rows = rows.filter((e) => e.device_id === +q.get("device_id")!);
    if (q.get("person_id")) rows = rows.filter((e) => e.person_id === +q.get("person_id")!);
    if (q.get("category")) rows = rows.filter((e) => e.category === q.get("category"));
    if (q.get("severity")) rows = rows.filter((e) => e.severity === q.get("severity"));
    if (q.get("unacknowledged") === "true") rows = rows.filter((e) => e.alert && !e.acknowledged_at);
    return [200, rows.slice(0, +(q.get("limit") || 300))];
  }
  if (p === "/api/recordings") return [200, RECS.slice(0, +(q.get("limit") || 200))];
  if (p === "/api/persons") return [200, PERSONS];
  if (p === "/api/rules") return [200, RULES];
  if (p === "/api/geofences") return [200, FENCES];
  if (p === "/api/routes") return [200, ROUTES];
  if (p === "/api/auth/users") return [200, USERS];
  if (p === "/api/health") return [200, { ok: true, ml_enabled: true, yolo_installed: true, face_models: true }];
  if (p === "/api/server-info") return [200, { lan_ips: ["192.168.1.20"], port: 8000, scheme: "https", hostname: "command-center", phone_base_url: "https://192.168.1.20:8000", sensor_page: "https://192.168.1.20:8000/sensor" }];
  if (p === "/api/cameras/health") return [200, [1, 2, 3, 4].map(health)];
  if (p === "/api/me/notifications") return [200, { enabled: true, min_severity: "high", categories: ["action", "interaction", "imu", "identity"], cooldown_s: 60, email: "security@example.com", telegram_bot_token: "", telegram_chat_id: "", webhook_url: "", include_snapshot: true, ui: {}, smtp_configured: true }];
  if (p === "/api/audit") {
    const acts = ["auth.login", "event.ack", "rule.update", "device.create", "person.enroll", "export.report", "user.password"];
    const rows = Array.from({ length: 60 }, (_, i) => { const a = q.get("action") || pick(acts); return { id: 60 - i, ts: iso(now() - i * rnd(8, 40) * 60e3), user_id: 1, username: pick(["admin", "operator1", "night_shift"]), action: a, method: a === "auth.login" ? "POST" : pick(["POST", "PATCH", "PUT"]), path: "/api/" + a.split(".")[0] + "s", status: 200, ip: "192.168.1." + Math.floor(rnd(20, 60)), detail: null }; });
    return [200, rows.slice(0, +(q.get("limit") || 60))];
  }
  if (p === "/api/reports/summary") return [200, summary(q)];
  let m = p.match(/\/api\/reports\/incident\/(\d+)/);
  if (m) {
    const e = EVENTS.find((x) => x.id === +m![1]) ?? EVENTS[0];
    const d = DEV.find((x) => x.id === e.device_id);
    return [200, { event: e, device: d ? { id: d.id, name: d.name } : null, person: PERSONS.find((x) => x.id === e.person_id) ?? null, acknowledged_by: e.acknowledged_at ? "operator1" : null, recording: RECS.find((r) => r.id === e.recording_id) ?? null, related: EVENTS.filter((x) => x.device_id === e.device_id && x.id !== e.id).slice(0, 5), history: [{ ts: e.ts, username: null, action: "event.created" }, ...(e.acknowledged_at ? [{ ts: e.acknowledged_at, username: "operator1", action: "event.ack" }] : [])] }];
  }
  if ((m = p.match(/\/api\/devices\/(\d+)\/track/))) return [200, track(+m[1], +(q.get("limit") || 1800))];
  if ((m = p.match(/\/api\/sensors\/(\d+)\/state/))) { const id = +m[1]; return [200, { person_id: id === 5 ? 5 : id === 6 ? 6 : null, person_name: id === 5 ? "Ali Raza" : id === 6 ? "Hamza Malik" : null, route_id: id === 6 ? 2 : 1, odometer_m: 3200 + (now() / 1000) % 900 * 1.3, gps: { route_offset_m: rnd(2, 9), zones: ["Campus boundary"] } }]; }
  if (p === "/api/actions/labels") return [200, { action: ["standing", "walking", "running", "sitting", "lying", "falling", "hands_up", "punching", "kicking", "bending", "waving", "climbing", "loitering"], interaction: ["none", "talking", "handshake", "hugging", "pushing", "fighting", "following", "handing_object"] }];
  if ((m = p.match(/\/api\/actions\/(\w+)\/dataset/))) { const labels = m[1] === "action" ? ["walking", "standing", "running", "sitting", "lying", "falling", "punching", "hands_up", "loitering"] : ["none", "talking", "handshake", "pushing", "fighting", "hugging"]; return [200, Object.fromEntries(labels.map((l) => { const imp = Math.floor(rnd(600, 2600)), rec = Math.floor(rnd(20, 160)), conf = Math.floor(rnd(10, 90)), cor = Math.floor(rnd(2, 30)); return [l, { imported: imp, recorded: rec, confirmed: conf, corrected: cor, pseudo: Math.floor(rnd(0, 200)), holdout: Math.floor(imp * 0.15), total: imp + rec + conf + cor }]; }))]; }
  if ((m = p.match(/\/api\/actions\/(\w+)\/models/))) return [200, ACTION_MODELS(m[1])];
  if (p.match(/\/api\/actions\/(\w+)\/training/)) return [200, { state: "idle", last_result: { ok: true, version: 4, arch: "st-gcn-lite", promoted: true, seconds: 1312, finished_at: iso(now() - 2 * 86400e3) }, new_labels: 37, auto_retrain_after: 100 }];
  if (p === "/api/sensors/models") return [200, { har: { backend: "onnx", labels: ["still", "walking", "running", "stairs", "fall", "vehicle"], meta: { macro_f1: 0.9 }, path: "models/har_v3.onnx" }, onnxruntime_providers: ["DmlExecutionProvider", "CPUExecutionProvider"], ml_device: "DirectML (AMD RX 6600)" }];
  if (p === "/api/sensors/dataset") { const labels = ["still", "walking", "running", "stairs", "fall", "vehicle"]; return [200, { labels, totals: labels.map((l) => ({ label: l, recordings: Math.floor(rnd(8, 60)), seconds: Math.floor(rnd(300, 4000)) })), recordings: Array.from({ length: 12 }, (_, i) => ({ id: 12 - i, device_id: pick([5, 6, 7]), label: pick(labels), started_at: iso(now() - i * 5 * 3600e3), seconds: Math.floor(rnd(20, 180)), source: pick(["phone", "esp32"]) })) }]; }
  return [404, { detail: "Not available in demo" }];
}
const realFetch = window.fetch.bind(window);
window.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
  const u = new URL(typeof input === "string" ? input : input instanceof URL ? input.href : input.url, location.href);
  if (!u.pathname.startsWith("/api/")) return realFetch(input, init);
  await new Promise((r) => setTimeout(r, rnd(60, 180)));
  const [status, body] = route((init?.method || "GET").toUpperCase(), u, init?.body);
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
};

// ---------- live simulation (fake WebSocket) ----------
function along(poly: [number, number][], f: number): [number, number] {
  const seg = poly.length - 1; const x = f * seg; const i = Math.min(seg - 1, Math.floor(x)); const k = x - i;
  return [poly[i][0] + (poly[i + 1][0] - poly[i][0]) * k, poly[i][1] + (poly[i + 1][1] - poly[i][1]) * k];
}
function health(id: number) {
  const fps = id === 4 ? rnd(11, 14) : rnd(14, 15);
  return { device_id: id, name: DEV[id - 1].name, state: id === 3 && Math.random() < 0.15 ? "degraded" : "ok", kind: DEV[id - 1].kind, problems: [], fps_in: +fps.toFixed(1), fps_proc: +(fps - rnd(0, 1)).toFixed(1), target_fps: 15, kbps: Math.round(rnd(900, 2200)), latency_ms: Math.round(rnd(70, 160)), net_latency_ms: Math.round(rnd(8, 40)), infer_ms: Math.round(rnd(24, 48)), rtt_ms: Math.round(rnd(10, 45)), frames_in: Math.floor(now() / 70) % 1e6, frames_processed: Math.floor(now() / 75) % 1e6, dropped: Math.floor(rnd(0, 40)), decode_errors: 0, reconnects: id === 3 ? 2 : 0, last_error: null, last_frame_age_s: 0.1, uptime_s: 86400 * 3 + (now() / 1000) % 86400, width: 1280, height: 720, brightness: id === 3 ? 0.31 : 0.55, sharpness: 0.7, low_light: id === 3, enhanced: id === 3, tamper: null };
}
const CYCLE = 36;
/** Scripted actors per camera at scene time t (seconds within a cycle). */
export function sceneActors(id: number, T: number): Actor[] {
  const t = T % CYCLE;
  const A = (o: Partial<Actor> & Pick<Actor, "id" | "x" | "y" | "h">): Actor => ({ vx: 1, pose: "walk", phase: 0, color: "#334155", action: "walking", ...o });
  if (id === 1) return [
    A({ id: 11, x: 0.1 + ((t * 0.025) % 0.85), y: 0.84, h: 0.46, color: "#1e3a8a", person_id: 1, person_name: "Usman Tariq" }),
    A({ id: 12, x: 0.92 - ((t * 0.018) % 0.8), y: 0.66, h: 0.3, vx: -1, color: "#3f3f46", phase: 1.3 }),
    A({ id: 13, x: 0.62, y: 0.56, h: 0.22, pose: "stand", color: "#57534e", action: t > 10 ? "loitering" : "standing", person_id: t > 10 ? 4 : null, person_name: t > 10 ? "Unknown #A17" : null }),
  ];
  if (id === 2) return [
    A({ id: 21, x: 0.5, y: 0.52, h: 0.25, pose: "stand", color: "#831843", action: "standing", person_id: 2, person_name: "Ayesha Khan" }),
    A({ id: 22, x: 0.2 + ((t * 0.02) % 0.6), y: 0.88, h: 0.5, color: "#14532d", action: "walking" }),
    A({ id: 23, x: 0.78, y: 0.72, h: 0.38, pose: t > 18 && t < 23 ? "hands_up" : "stand", color: "#7c2d12", action: t > 18 && t < 23 ? "hands_up" : "talking", person_id: 3, person_name: "Bilal Ahmed" }),
  ];
  if (id === 3) {
    const fallen = t > 16 && t < 30;
    return [
      A({ id: 31, x: fallen ? 0.55 : 0.15 + Math.min(t, 16) * 0.025, y: 0.82, h: 0.42, pose: fallen ? "lying" : "walk", color: "#0f766e", action: fallen ? (t < 19 ? "falling" : "lying") : "walking" }),
      A({ id: 32, x: 0.95 - ((t * 0.03) % 0.4), y: 0.62, h: 0.24, vx: -1, pose: t > 22 ? "run" : "walk", color: "#44403c", action: t > 22 ? "running" : "walking" }),
    ];
  }
  const fight = t > 12 && t < 24;
  const ax = fight ? 0.44 : 0.15 + Math.min(t, 12) * 0.024, bx = fight ? 0.58 : 0.87 - Math.min(t, 12) * 0.024;
  return [
    A({ id: 41, x: ax, y: 0.86, h: 0.55, pose: fight ? "punch" : "walk", color: "#991b1b", action: fight ? "punching" : "walking" }),
    A({ id: 42, x: bx, y: 0.84, h: 0.53, vx: -1, pose: fight ? "push" : "walk", color: "#1e40af", phase: 2, action: fight ? "pushing" : "walking" }),
  ];
}
const SCRIPTED: Record<number, { at: number; tpl: (typeof TEMPLATES)[number]; extra?: Any }[]> = {
  1: [{ at: 12, tpl: TEMPLATES[4] }, { at: 26, tpl: TEMPLATES[3] }],
  2: [{ at: 19, tpl: TEMPLATES[10] }, { at: 5, tpl: TEMPLATES[5] }],
  3: [{ at: 17, tpl: TEMPLATES[0] }],
  4: [{ at: 14, tpl: TEMPLATES[1] }],
};

class FakeWS {
  readyState = 0; onopen: Any = null; onclose: Any = null; onmessage: Any = null; onerror: Any = null;
  private timers: number[] = [];
  private t0 = performance.now();
  private recording: Record<number, number> = {};
  constructor() {
    setTimeout(() => { this.readyState = 1; this.onopen?.({}); this.emit({ type: "hello", online_devices: DEV.map((d) => d.id) }); this.start(); }, 250);
  }
  emit(m: Any) { this.onmessage?.({ data: JSON.stringify(m) }); }
  send() { /* demo: commands are accepted silently */ }
  close() { this.timers.forEach(clearInterval); this.readyState = 3; }
  private every(ms: number, fn: () => void) { this.timers.push(window.setInterval(fn, ms)); }
  private canvases = new Map<number, HTMLCanvasElement>();
  private event(tpl: (typeof TEMPLATES)[number], devId: number, extra?: Any) {
    const e = mkEvent(now(), tpl, devId, extra); e.acknowledged_at = null; EVENTS.unshift(e);
    if (e.recording_id) this.recording[devId] = now() + 15000;
    this.emit({ type: e.alert ? "alert" : "event", event: { ...e, event_type: e.type, rule: RULES.find((r) => r.target === e.type)?.name ?? null } });
  }
  private frame(id: number, T: number) {
    let c = this.canvases.get(id); if (!c) { c = document.createElement("canvas"); c.width = 640; c.height = 360; this.canvases.set(id, c); }
    const ctx = c.getContext("2d")!;
    drawBackground(ctx, 640, 360, SCENES[id]);
    const actors = sceneActors(id, T).sort((a, b) => a.y - b.y);
    const dets = actors.map((a) => {
      const kp = keypoints(a, T); drawPerson(ctx, kp, 640, 360, a.color);
      const b = bbox(kp);
      const fw = (b[2] - b[0]) * 0.3;
      return { track_id: a.id, bbox: b, conf: 0.9, action: a.action, action_conf: +(0.78 + ((a.id * 7) % 20) / 100).toFixed(2), person_id: a.person_id ?? null, person_name: a.person_name ?? null, keypoints: kp, source: "body", global_id: a.person_id ? `G${a.person_id}` : null, face_bbox: a.pose === "lying" ? undefined : [kp[0][0] - fw / 2, kp[0][1] - fw * 0.9, kp[0][0] + fw / 2, kp[0][1] + fw * 0.7] };
    });
    drawOsd(ctx, 640, `CAM ${String(id).padStart(2, "0")}  ${DEV[id - 1].name.toUpperCase()}`);
    this.emit({ type: "frame", device_id: id, ts: now() / 1000, jpeg: c.toDataURL("image/jpeg", 0.72).split(",")[1], width: 640, height: 360, detections: dets, recording: (this.recording[id] ?? 0) > now(), latency_ms: Math.round(rnd(80, 150)) });
  }
  private start() {
    const T = () => (performance.now() - this.t0) / 1000 + 6;
    let last = T();
    this.every(150, () => {
      const t = T();
      for (const id of [1, 2, 3, 4]) {
        const o = id * 9; // cameras run out of phase so alerts are spread out
        this.frame(id, t + o);
        if (Math.floor((t + o) / CYCLE) % 2) continue; // scripted alerts every other cycle only
        for (const s of SCRIPTED[id]) { const a = (last + o) % CYCLE, b = (t + o) % CYCLE; if (a < s.at && b >= s.at) this.event(s.tpl, id); }
      }
      last = t;
    });
    // ensure scene time for event checks matches drawn time: cameras use offset id*3
    const gpsRoute = (id: number) => (id === 6 ? ROUTES[1] : ROUTES[0]);
    this.every(1000, () => {
      for (const id of [5, 6, 7]) {
        const r = gpsRoute(id); const f = (((now() / 1000) + id * 200) % 900) / 900;
        const [lat, lon] = id === 7 ? [C[0] + 0.0002 + Math.sin(now() / 60000) * 0.0003, C[1] + 0.0024] : along(r.polyline, f);
        const [la2, lo2] = along(r.polyline, Math.min(1, f + 0.001));
        this.emit({ type: "gps", device_id: id, lat: lat + rnd(-5e-6, 5e-6), lon: lon + rnd(-5e-6, 5e-6), accuracy: rnd(4, 9), speed: id === 7 ? 0.4 : rnd(1.1, 1.6), heading: (Math.atan2(lo2 - lon, la2 - lat) * 180) / Math.PI, altitude: 540 });
      }
    });
    let steps = 4120;
    this.every(100, () => {
      const t = performance.now() / 1000;
      for (const id of [5, 6, 7]) {
        const walk = id !== 7; const fallSpike = id === 6 && (t % 90) > 60 && (t % 90) < 60.6;
        const ax = Math.sin(t * 11 + id) * (walk ? 2.2 : 0.3) + rnd(-0.3, 0.3), ay = 9.81 + Math.cos(t * 11) * (walk ? 1.8 : 0.2) + (fallSpike ? 18 : 0), az = rnd(-0.6, 0.6);
        const gx = Math.sin(t * 5 + id) * (walk ? 0.8 : 0.1), gy = rnd(-0.2, 0.2) + (fallSpike ? 4 : 0), gz = Math.cos(t * 4) * (walk ? 0.5 : 0.05);
        if (walk) steps += Math.random() < 0.18 ? 1 : 0;
        this.emit({ type: "imu", device_id: id, acc: Math.hypot(ax, ay, az), gyro: Math.hypot(gx, gy, gz), state: fallSpike ? "fall" : walk ? "walking" : "still", ax, ay, az, gx, gy, gz, steps: steps + id * 300, battery: [0, 0, 0, 0, 0, 82, 64, 91][id], orientation: { alpha: (t * 20) % 360, beta: 70 + Math.sin(t) * 8, gamma: Math.cos(t) * 5 } });
      }
    });
    let lastFall = 0;
    this.every(500, () => {
      const t = performance.now() / 1000;
      if (t % 90 > 60 && t % 90 < 61 && t - lastFall > 30) {
        lastFall = t;
        this.event(TEMPLATES[8], 6);
        this.emit({ type: "fall_check", device_id: 6, event_id: nextId - 1, deadline_ts: now() / 1000 + 20 });
        setTimeout(() => this.emit({ type: "fall_check_result", device_id: 6, event_id: nextId - 1, ok: true }), 9000);
      }
    });
    this.every(2000, () => [1, 2, 3, 4].forEach((id) => this.emit({ type: "camera_health", ...health(id) })));
    this.every(23000, () => { const tpl = pick([TEMPLATES[7], TEMPLATES[9], TEMPLATES[11], TEMPLATES[13], TEMPLATES[14], TEMPLATES[6]]); this.event(tpl, pick(tpl[3] ?? [1])); });
    setTimeout(() => {
      this.emit({ type: "fusion_link", wearable_id: 5, camera_id: 1, track_id: 11, person_id: 5, score: 0.91, method: "gps+gait", linked: true });
      [5, 6, 7].forEach((id) => this.emit({ type: "wearable_status", device_id: id, imu_live: true, visibility: "visible" }));
    }, 1500);
  }
}
(window as Any).WebSocket = FakeWS;
