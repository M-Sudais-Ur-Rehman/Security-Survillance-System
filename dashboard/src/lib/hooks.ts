import { DependencyList, useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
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
