import { DependencyList, useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { api } from "./api";
import { useSearchParams } from "react-router-dom";
import { getPrefs } from "./prefs";

/** Fetch JSON on mount / when deps change. Returns data, loading, error and a reload function. */
export function useApi<T>(path: string | null, deps: DependencyList = [], opts: { fallback?: T } = {}) {
  const [data, setData] = useState<T | undefined>(opts.fallback);
  const [loading, setLoading] = useState(!!path);
  useEffect(() => { if (!path) setLoading(false); }, [path]);
  const [error, setError] = useState<string | null>(null);
  const seq = useRef(0);
  const load = useCallback(async () => {
    if (!path) return;
    const n = ++seq.current;
    setLoading(true);
    try {
      const d = await api<T>(path);
      if (n === seq.current) { setData(d); setError(null); }
    } catch (e) {
      if (n === seq.current) setError((e as Error).message);
    } finally {
      if (n === seq.current) setLoading(false);
    }
  }, [path]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { load(); }, [load, ...deps]); // eslint-disable-line react-hooks/exhaustive-deps
  return { data, setData, loading, error, reload: load };
}

export interface ServerInfo { lan_ips: string[]; port: number; scheme: string; phone_base_url?: string; sensor_page?: string; hostname?: string }

/** LAN address phones should use. Prefers the backend's /api/server-info, else guesses from the browser URL. */
export function useServerInfo() {
  const { data } = useApi<ServerInfo>("/api/server-info");
  const override = getPrefs().sensorHost;
  const guessPort = location.port === "5173" ? 8000 : Number(location.port || (location.protocol === "https:" ? 443 : 80));
  const isLocal = ["localhost", "127.0.0.1", "::1"].includes(location.hostname);
  const lan = data?.lan_ips?.find((ip) => !ip.startsWith("127.")) ?? (isLocal ? null : location.hostname);
  const serverBase = data?.phone_base_url?.replace(/\/$/, "");
  const serverHost = serverBase && !/localhost|127\.0\.0\.1/.test(serverBase) ? serverBase.replace(/^https?:\/\//, "") : null;
  const host = override || serverHost || (lan ? `${lan}:${data?.port ?? guessPort}` : null);
  const scheme = serverBase?.startsWith("http://") ? "http" : data?.scheme ?? "https";
  return {
    info: data,
    host,
    needsHost: !host,
    sensorUrl: (token: string) => (host ? `${scheme}://${host}/sensor/?token=${token}` : `https://<laptop-ip>:${guessPort}/sensor/?token=${token}`),
  };
}

export function useInterval(fn: () => void, ms: number | null) {
  const ref = useRef(fn);
  ref.current = fn;
  useEffect(() => {
    if (ms == null) return;
    const t = setInterval(() => ref.current(), ms);
    return () => clearInterval(t);
  }, [ms]);
}

/** Re-render every `ms` (for "x seconds ago" labels). */
export function useTick(ms = 10000) {
  const [, set] = useState(0);
  useInterval(() => set((n) => n + 1), ms);
}

/** ?device=<id> deep links: returns the id and scrolls the element with id "device-<id>" into view. */
export function useHighlight(param = "device") {
  const [params] = useSearchParams();
  const id = Number(params.get(param)) || null;
  useEffect(() => {
    if (!id) return;
    const t = setTimeout(() => document.getElementById(`${param}-${id}`)?.scrollIntoView({ behavior: "smooth", block: "center" }), 350);
    return () => clearTimeout(t);
  }, [id, param]);
  return id;
}
/** Ring + glow for the element a deep link points at. */
export const highlightCls = "ring-2 ring-brand/70 shadow-glow";

/** One shared 1-second clock for every "waiting 3m 12s" label on a page (instead of a timer per row). */
const secListeners = new Set<() => void>();
let secTimer = 0;
let secNow = Date.now();
function subscribeSecond(l: () => void) {
  secListeners.add(l);
  if (!secTimer) secTimer = window.setInterval(() => { secNow = Date.now(); secListeners.forEach((f) => f()); }, 1000);
  return () => { secListeners.delete(l); if (!secListeners.size) { clearInterval(secTimer); secTimer = 0; } };
}
export const useSecond = () => useSyncExternalStore(subscribeSecond, () => secNow);
