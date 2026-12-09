// System health: per-camera stream quality (camera-reliability branch: camera_health WS + /api/cameras/health).
import { useEffect, useMemo } from "react";
import { Line, LineChart, ResponsiveContainer, YAxis } from "recharts";
import { Activity, Cpu, Gauge, HeartPulse, RotateCcw, Server } from "lucide-react";
import { toast } from "sonner";
import { ApiError, Health, post } from "@/lib/api";
import { canOperate, useAuth } from "@/lib/auth";
import { useApi, useTick, highlightCls, useHighlight } from "@/lib/hooks";
import { CameraHealth, useLive, useLiveStore } from "@/lib/live";
import { cn, deviceColor, titleCase } from "@/lib/utils";
import { Badge, Button, Card, CardHeader, EmptyState, PageHeader, Stat, StatusDot } from "@/components/ui";

const STATE_TONE = { ok: "green", degraded: "amber", stalled: "red", offline: "slate" } as const;
const fmt = (v: number | null | undefined, unit = "", d = 0) => (v == null ? "—" : `${v.toFixed(d)}${unit}`);
const fmtUp = (s?: number) => (!s ? "—" : s < 3600 ? `${Math.floor(s / 60)}m` : `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`);

function Spark({ id }: { id: number }) {
  const store = useLiveStore();
  useTick(2000);
  const data = store.latencyHist.get(id) || [];
  if (data.length < 2) return <div className="h-10 text-[11px] leading-10 text-slate-600">collecting…</div>;
  return (
    <ResponsiveContainer width="100%" height={40}>
      <LineChart data={data}><YAxis hide domain={[0, "auto"]} /><Line dataKey="latency" stroke="#22d3ee" dot={false} strokeWidth={1.5} isAnimationActive={false} /></LineChart>
    </ResponsiveContainer>
  );
}

export default function HealthPage() {
  const focusId = useHighlight();
  const { user } = useAuth();
  const store = useLiveStore();
  const devices = useLive((s) => s.devices);
  const online = useLive((s) => s.online);
  const live = useLive((s) => s.health);
  const frameStats = useLive((s) => s.frameStats);
  const connected = useLive((s) => s.connected);
  const { data: initial, error } = useApi<CameraHealth[] | Record<string, CameraHealth>>("/api/cameras/health");
  const { data: sys } = useApi<Health>("/api/health");
  useTick(3000);

  useEffect(() => { // seed the store from REST so the page isn't empty for the first second
    if (!initial) return;
    const list = Array.isArray(initial) ? initial : Object.values(initial);
    if (list.length) store.set({ health: { ...Object.fromEntries(list.map((h) => [h.device_id, { ...h, t: Date.now() }])), ...store.state.health } });
  }, [initial, store]);

  const rows = useMemo(() => devices.map((d) => {
    const h = live[d.id];
    const stale = h?.t && Date.now() - h.t > 5000;
    const fs = frameStats[d.id];
    const state: CameraHealth["state"] = !online.has(d.id) ? "offline" : h && !stale ? h.state : fs ? "ok" : "stalled";
    return { d, h: stale ? undefined : h, fs, state };
  }), [devices, live, online, frameStats]);
  const counts = { ok: rows.filter((r) => r.state === "ok").length, degraded: rows.filter((r) => r.state === "degraded").length, bad: rows.filter((r) => r.state === "stalled").length };
  const avgLat = rows.filter((r) => r.h?.latency_ms != null || r.fs).map((r) => r.h?.latency_ms ?? r.fs!.latency);
  const avgInfer = rows.map((r) => r.h?.infer_ms).filter((v): v is number => v != null);

  async function restart(id: number, name: string) {
    try { await post(`/api/devices/${id}/restart`); toast.success(`Restarting ${name}`); }
    catch (e) { toast.error([404, 405].includes((e as ApiError).status) ? "Remote restart needs the camera-reliability update" : (e as Error).message); }
  }

  return (
    <div className="p-4 lg:p-6">
      <PageHeader title="System Health" subtitle="Live stream quality, latency and AI throughput for every camera" icon={<HeartPulse size={20} />} />
      <div className="mb-5 grid grid-cols-2 gap-4 xl:grid-cols-4">
        <Stat label="Healthy streams" value={<>{counts.ok}<span className="text-base text-slate-500">/{devices.length}</span></>} icon={<Activity size={19} />} tone="green" hint={`${counts.degraded} degraded · ${counts.bad} stalled`} />
        <Stat label="Avg. end-to-end latency" value={avgLat.length ? `${Math.round(avgLat.reduce((a, b) => a + b, 0) / avgLat.length)} ms` : "—"} icon={<Gauge size={19} />} tone="brand" hint="camera → dashboard" />
        <Stat label="Avg. inference" value={avgInfer.length ? `${Math.round(avgInfer.reduce((a, b) => a + b, 0) / avgInfer.length)} ms` : "—"} icon={<Cpu size={19} />} tone="violet" hint="per processed frame" />
        <Stat label="Server" value={connected ? "Online" : "Offline"} icon={<Server size={19} />} tone={connected ? "green" : "red"} hint={sys ? `ML ${sys.ml_enabled ? "on" : "off"} · YOLO ${sys.yolo_installed ? "✓" : "✗"} · faces ${sys.face_models ? "✓" : "✗"}` : ""} />
      </div>
      {error && !Object.keys(live).length && (
        <div className="mb-4 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-2.5 text-sm text-amber-200">Detailed stream metrics arrive with the camera-reliability update. Showing basic stats from the video feed meanwhile.</div>
      )}
      {devices.length === 0 ? <EmptyState icon={<HeartPulse size={22} />} title="No devices">Add a camera or phone on the Devices page.</EmptyState> : (
        <div className="grid gap-4 lg:grid-cols-2 2xl:grid-cols-3">
          {rows.map(({ d, h, fs, state }) => (
            <Card key={d.id} id={`device-${d.id}`} className={cn(focusId === d.id && highlightCls, state === "stalled" && "border-red-500/40", state === "degraded" && "border-amber-500/30")}>
              <CardHeader title={<span className="flex items-center gap-2"><span className="h-2 w-2 rounded-full" style={{ background: deviceColor(d.id) }} />{d.name}</span>}
                subtitle={`${titleCase(h?.kind ?? (d as { kind?: string }).kind ?? "phone")}${h?.width ? ` · ${h.width}×${h.height}` : ""} · up ${fmtUp(h?.uptime_s)}`}
                actions={<div className="flex items-center gap-2"><StatusDot online={state === "ok"} pulse={false} /><Badge tone={STATE_TONE[state]}>{state}</Badge>
                  {canOperate(user) && online.has(d.id) && <Button size="sm" variant="ghost" aria-label={`Restart ${d.name}`} title="Restart camera" onClick={() => restart(d.id, d.name)}><RotateCcw size={13} /></Button>}</div>} />
              <div className="grid grid-cols-4 gap-px bg-line text-center">
                {[["FPS in/proc", h ? `${fmt(h.fps_in, "", 1)}/${fmt(h.fps_proc, "", 1)}` : fs ? `${fs.fps}` : "—"], ["Latency", h ? fmt(h.latency_ms, " ms") : fs ? `${fs.latency} ms` : "—"], ["Inference", fmt(h?.infer_ms, " ms")], ["Bitrate", h?.kbps != null ? `${Math.round(h.kbps)} kb/s` : "—"],
                  ["Dropped", fmt(h?.dropped)], ["Reconnects", fmt(h?.reconnects)], ["Brightness", h?.brightness != null ? `${Math.round(h.brightness)}${h.low_light ? " 🌙" : ""}` : "—"], ["Net RTT", fmt(h?.rtt_ms ?? h?.net_latency_ms, " ms")]].map(([k, v]) => (
                  <div key={k} className="bg-bg-panel px-2 py-2"><div className="text-[10px] uppercase tracking-wider text-slate-500">{k}</div><div className="font-mono text-sm text-slate-200">{v}</div></div>
                ))}
              </div>
              <div className="px-4 pt-2"><div className="text-[10px] uppercase tracking-wider text-slate-500">Latency, last 2 min</div><Spark id={d.id} /></div>
              {h?.tamper && <div className="border-t border-red-500/30 bg-red-500/10 px-4 py-2 text-xs font-medium text-red-200">Possible tampering: camera {h.tamper}</div>}
              {(h?.problems?.length || h?.last_error) ? (
                <div className="border-t border-line px-4 py-2 text-xs text-amber-200">{[...(h.problems ?? []), h.last_error].filter(Boolean).join(" · ")}</div>
              ) : null}
              {h?.timings_ms && Object.keys(h.timings_ms).length > 0 && (
                <div className="flex flex-wrap gap-1.5 border-t border-line px-4 py-2">{Object.entries(h.timings_ms).map(([k, v]) => <Badge key={k}>{k} {v} ms</Badge>)}</div>
              )}
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}
