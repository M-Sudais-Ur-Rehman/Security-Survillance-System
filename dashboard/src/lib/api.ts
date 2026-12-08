// Thin REST client. Token is stored in localStorage and sent as a Bearer header.
export type Role = "admin" | "operator" | "viewer";
export type Severity = "low" | "medium" | "high" | "critical";

export interface User { id: number; username: string; role: Role; is_active: boolean }
export interface Device {
  id: number; name: string; token: string; last_seen: string | null;
  last_lat: number | null; last_lon: number | null; online: boolean;
  privacy_masks?: [number, number][][] | null; blur_faces?: "off" | "unknown" | "all" | null;
  kind?: string; role?: string; source?: string | null; enabled?: boolean;
}
/** Devices that stream video. Wearables (role "wearable", or sensor-only kinds) never get a camera tile. */
export const isCamera = (d: Pick<Device, "kind" | "role">) =>
  d.role !== "wearable" && d.kind !== "esp32" && d.kind !== "simulator";
/** Devices that can carry GPS/IMU: phones and wearables, not fixed IP/USB/file cameras or camera-only phones. */
export const hasSensors = (d: Pick<Device, "kind" | "role">) =>
  d.role !== "camera" && !["usb", "rtsp", "http", "file"].includes(d.kind ?? "phone");
export interface EventFeedback { correct: boolean; label: string | null; by?: string | number; at?: string; sample_id?: number }
export interface EventRow {
  id: number; ts: string; device_id: number | null; category: string; type: string; severity: Severity | string;
  track_id: number | null; person_id: number | null; confidence: number | null; lat: number | null; lon: number | null;
  data: Record<string, unknown> & { task?: string; window_file?: string; feedback?: EventFeedback; name?: string };
  snapshot_path: string | null; recording_id: number | null; alert: boolean; acknowledged_at: string | null;
  /** alert case workflow */
  case_status?: CaseStatus | null; assigned_to?: number | null; resolved_at?: string | null; disposition?: Disposition | null; acknowledged_by?: number | null;
}
export type CaseStatus = "new" | "acknowledged" | "investigating" | "resolved";
export type Disposition = "true_alarm" | "false_alarm" | "test" | "duplicate" | "other";
export const DISPOSITIONS: { value: Disposition; label: string; hint: string }[] = [
  { value: "true_alarm", label: "Real incident", hint: "Something actually happened and was handled" },
  { value: "false_alarm", label: "False alarm", hint: "Detection was wrong; counts toward the false-alarm rate" },
  { value: "test", label: "Test / drill", hint: "Triggered on purpose" },
  { value: "duplicate", label: "Duplicate", hint: "Same incident as another alert" },
  { value: "other", label: "Other", hint: "Closed for another reason" },
];
export interface Activity { id: number; ts: string; user_id: number | null; username: string | null; kind: string; text: string; data: Record<string, unknown> }
export interface DirectoryUser { id: number; username: string; role: Role }
export interface QueueCounts {
  active: number; unacknowledged: number; investigating: number; mine: number; unassigned: number; critical_unacknowledged: number;
  by_severity: Record<string, number>; resolved_24h: number; alerts_24h: number; mtta_24h_seconds: number | null; oldest_unacknowledged: string | null;
}
/** Case status, also for rows created before the workflow existed. */
export const caseOf = (e: Pick<EventRow, "case_status" | "acknowledged_at">): CaseStatus =>
  (e.case_status && e.case_status !== "new" ? e.case_status : e.acknowledged_at ? "acknowledged" : "new");
export interface Recording { id: number; device_id: number; started_at: string; ended_at: string | null; trigger: string; frames: number }
export interface Person { id: number; name: string; category: string; notes: string; face_count: number }
export interface Rule { id: number; name: string; kind: string; target: string; device_id: number | null; severity: string; record_clip: boolean; enabled: boolean }
export interface Geofence { id: number; name: string; polygon: [number, number][]; mode: "inside" | "outside" | string }
export interface TrackPoint { ts: string; lat: number | null; lon: number | null; acc: number | null; gyro: number | null; state: string | null }
export interface SystemInfo { lan_ips: string[]; port: number; scheme: string; hostname: string; public_host?: string | null }
export interface Health { ok: boolean; ml_enabled: boolean; yolo_installed: boolean; face_models: boolean }
export interface Stats {
  devices: number; events_today: number; alerts_today: number; unacknowledged: number;
  recordings: number; persons: number; by_category: Record<string, number>; hourly: { hour: string; events: number; alerts: number }[];
}

// ---- action-learning API (action-learning thread) ----
export type Task = "action" | "interaction";
export type LabelSet = Record<Task, string[]>;
export type DatasetStats = Record<string, Partial<Record<"recorded" | "confirmed" | "corrected" | "imported" | "pseudo" | "holdout" | "total", number>> & Record<string, number>>;
export interface ModelVersion {
  version: number; arch: string; created_at: string; promoted: boolean; decision?: string; n_train?: number;
  holdout?: { macro_f1?: number; accuracy?: number; per_class?: Record<string, number>; confusions?: unknown };
}
export interface ModelsInfo { active: number; versions: ModelVersion[]; history?: unknown[] }
export interface TrainingResult { ok: boolean; message?: string; version?: number; arch?: string; promoted?: boolean; seconds?: number; finished_at?: string }
export interface TrainingStatus { state: "idle" | "running"; step?: string; last_result?: TrainingResult | null; new_labels?: number; auto_retrain_after?: number }

export const getToken = () => localStorage.getItem("token");

export class ApiError extends Error { constructor(public status: number, msg: string, public body?: unknown) { super(msg); } }

export async function api<T>(path: string, opts: RequestInit = {}): Promise<T> {
  const headers = new Headers(opts.headers);
  const token = getToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (opts.body && !(opts.body instanceof FormData) && !(opts.body instanceof URLSearchParams)) {
    headers.set("Content-Type", "application/json");
  }
  const res = await fetch(path, { ...opts, headers });
  if (res.status === 401 && !path.endsWith("/login")) {
    localStorage.removeItem("token");
    window.location.href = "/login";
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const detail = typeof body.detail === "string" ? body.detail
      : Array.isArray(body.detail) ? body.detail.map((d: { msg: string }) => d.msg).join(", ")
      : body.detail && typeof body.detail.message === "string" ? body.detail.message : res.statusText;
    throw new ApiError(res.status, detail || `HTTP ${res.status}`, body.detail);
  }
  if (res.status === 204) return undefined as T;
  return res.json();
}

export const post = <T>(path: string, body?: unknown) => api<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });
export const put = <T>(path: string, body: unknown) => api<T>(path, { method: "PUT", body: JSON.stringify(body) });
export const patch = <T>(path: string, body: unknown) => api<T>(path, { method: "PATCH", body: JSON.stringify(body) });
export const del = <T = { ok: boolean }>(path: string) => api<T>(path, { method: "DELETE" });

/** URL usable in <img>/<video> src (they can't send headers). */
export const authUrl = (path: string) => `${path}${path.includes("?") ? "&" : "?"}token=${getToken()}`;

/** SQLite returns naive UTC timestamps; make sure they're parsed as UTC. */
export const parseTs = (s: string) => new Date(/[zZ]|[+-]\d\d:\d\d$/.test(s) ? s : s + "Z");
export const fmtTs = (s: string) => parseTs(s).toLocaleString();
export const fmtTime = (s: string) => parseTs(s).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
export function timeAgo(s: string | Date) {
  const d = typeof s === "string" ? parseTs(s) : s;
  const sec = Math.max(0, Math.round((Date.now() - d.getTime()) / 1000));
  if (sec < 5) return "just now";
  if (sec < 60) return `${sec}s ago`;
  if (sec < 3600) return `${Math.floor(sec / 60)}m ago`;
  if (sec < 86400) return `${Math.floor(sec / 3600)}h ago`;
  return `${Math.floor(sec / 86400)}d ago`;
}

// ---- reports & audit ----
export interface ReportSummary {
  since: string; until: string;
  totals: { events: number; alerts: number; acknowledged: number; resolved?: number; false_alarms?: number; false_alarm_rate?: number | null; mttr_seconds?: number | null; ack_rate: number | null; mtta_seconds: number | null; median_tta_seconds: number | null; recordings: number; recorded_seconds: number };
  by_day: { day: string; events: number; alerts: number }[];
  heatmap: number[][];
  by_type: { category: string; type: string; count: number }[];
  by_category: Record<string, number>;
  by_severity: Record<string, number>;
  by_device: { device_id: number | null; name: string; events: number; alerts: number; acked: number; critical: number }[];
  points: [number, number, string, boolean][];
}
export interface AuditRow { id: number; ts: string; user_id: number | null; username: string | null; action: string; method: string; path: string; status: number; ip: string | null; detail: string | null }
export interface IncidentReport {
  event: EventRow; device: { id: number; name: string } | null; person: { id: number; name: string; category: string } | null;
  acknowledged_by: string | null; recording: { id: number; started_at: string; ended_at: string | null; frames: number } | null;
  related: EventRow[]; history: { ts: string; username: string | null; action: string }[];
  case?: { status: CaseStatus; disposition: Disposition | null; resolved_at: string | null; assignee: string | null; activity: Omit<Activity, "id" | "user_id">[] };
}
export const fmtDuration = (sec: number | null | undefined) => {
  if (sec == null) return "—";
  if (sec < 60) return `${Math.round(sec)}s`;
  if (sec < 3600) return `${Math.floor(sec / 60)}m ${Math.round(sec % 60)}s`;
  return `${Math.floor(sec / 3600)}h ${Math.round((sec % 3600) / 60)}m`;
};

// ---- person identities + duplicate detection ----
export interface IdentitySighting { id: number; device_id: number | null; device_name: string; first: number; last: number; seconds: number; via: string; has_face: boolean; thumb: boolean }
export interface Identity {
  id: number; global_id: string; name: string | null; display_name: string | null; person_id: number | null; person_name: string | null;
  notes: string; first_seen: number; last_seen: number; face_obs: number; has_face: boolean; has_body: boolean;
  devices: number[]; wearable_ids: number[]; status: string; merged_into: number | null; thumb: boolean;
  active_on: number[]; sighting_count: number | null; sightings: IdentitySighting[]; open_conflicts?: number;
}
export interface IdentityConflictRow {
  id: number; created_at: string; kind: string; status: string; severity: string; score: number | null; data: Record<string, unknown>;
  identity_a: { id: number; global_id: string; display_name: string | null; thumb: boolean; last_seen: number; merged: boolean } | null;
  identity_b: IdentityConflictRow["identity_a"];
  person_a: { id: number; name: string | null } | null; person_b: { id: number; name: string | null } | null;
  device_a: { id: number; name: string | null } | null; device_b: { id: number; name: string | null } | null;
}
export interface IdentityDetail extends Identity {
  wearables: { id: number; name: string; assigned: boolean; lat: number | null; lon: number | null; battery: number | null; last_seen: string | null }[];
  conflicts: { id: number; kind: string; status: string; severity: string; created_at: string; other: number | null; data: Record<string, unknown> }[];
  distinct_from: number[];
}
export interface IdentityStats { identities: number; seen_24h: number; seen_1h: number; named: number; enrolled: number; with_face: number; on_camera_now: number; open_conflicts: number; conflicts_by_kind: Record<string, number> }
export interface DuplicateMatch { person_id: number; name: string; similarity: number }
export const epochAgo = (t: number) => timeAgo(new Date(t * 1000));
export const fmtEpoch = (t: number) => new Date(t * 1000).toLocaleString();
