// Thin REST client. Token is stored in localStorage and sent as a Bearer header.
export type Role = "admin" | "operator" | "viewer";
export interface User { id: number; username: string; role: Role; is_active: boolean }
export interface Device { id: number; name: string; token: string; last_seen: string | null; last_lat: number | null; last_lon: number | null; online: boolean }
export interface EventRow {
  id: number; ts: string; device_id: number | null; category: string; type: string; severity: string;
  track_id: number | null; person_id: number | null; confidence: number | null; lat: number | null; lon: number | null;
  data: Record<string, unknown>; snapshot_path: string | null; recording_id: number | null; alert: boolean; acknowledged_at: string | null;
}
export interface Recording { id: number; device_id: number; started_at: string; ended_at: string | null; trigger: string; frames: number }
export interface Person { id: number; name: string; category: string; notes: string; face_count: number }
export interface Rule { id: number; name: string; kind: string; target: string; device_id: number | null; severity: string; record_clip: boolean; enabled: boolean }
export type Task = "action" | "interaction";
export interface Feedback { correct: boolean; label: string; by: string; at: string; sample_id: number }
export interface EvalMetrics { n: number; accuracy: number | null; macro_f1: number | null; per_class: Record<string, number>; confusions: { true: string; pred: string; n: number }[] }
export interface ModelVersion {
  version: number; arch: string; created_at: string; promoted: boolean; decision: string; reason: string; trained_by: string | null;
  n_train: number; n_pseudo: number; train_counts: Record<string, number>; classes: string[]; holdout: EvalMetrics;
  compared_to: { version: number; holdout: EvalMetrics }; candidates: { arch: string; holdout: EvalMetrics }[];
  train_info: { device?: string; seconds?: number; epochs?: number };
}
export interface ModelsInfo { active: number; versions: ModelVersion[]; history: { ts: string; from: number; to: number; by: string | null; reason: string }[] }
export interface TrainingStatus { state: "idle" | "running"; step?: string; last_result?: { ok: boolean; message: string; version?: number; promoted?: boolean }; new_labels: number; auto_retrain_after: number }
export type DatasetStats = Record<string, Record<string, number>>;
export interface Geofence { id: number; name: string; polygon: [number, number][]; mode: string }

export const getToken = () => localStorage.getItem("token");

export async function api<T>(path: string, opts: RequestInit = {}): Promise<T> {
  const headers = new Headers(opts.headers);
  const token = getToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (opts.body && !(opts.body instanceof FormData) && !(opts.body instanceof URLSearchParams)) {
    headers.set("Content-Type", "application/json");
  }
  const res = await fetch(path, { ...opts, headers });
  if (res.status === 401) {
    localStorage.removeItem("token");
    window.location.href = "/";
  }
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
  return res.json();
}

/** URL usable in <img>/<video> src (they can't send headers). */
export const authUrl = (path: string) => `${path}${path.includes("?") ? "&" : "?"}token=${getToken()}`;

/** SQLite returns naive UTC timestamps; make sure they're parsed as UTC. */
export const parseTs = (s: string) => new Date(/[zZ]|[+-]\d\d:\d\d$/.test(s) ? s : s + "Z");
export const fmtTs = (s: string) => parseTs(s).toLocaleString();
