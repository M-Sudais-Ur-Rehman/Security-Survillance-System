import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Bar, BarChart, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Activity, ArrowRight, BarChart3, BellRing, Cctv, Check, Circle, Film, Gauge as GaugeIcon, MapPinned, PlayCircle, Radio, Rocket, ScanFace, Siren, Timer, UserCheck, Users, X } from "lucide-react";
import { toast } from "sonner";
import { AssignMenu, CaseStatusBadge } from "@/components/CaseActions";
import { bulk, threatLevel } from "@/lib/cases";
import { canOperate } from "@/lib/auth";
import { api, fmtDuration, timeAgo } from "@/lib/api";
import { isAdmin, useAuth } from "@/lib/auth";
import { useSetupSteps } from "@/lib/setup";
import { EventRow, isCamera, parseTs, Recording, Person } from "@/lib/api";
import { useApi, useTick } from "@/lib/hooks";
import { useLive, useLiveStore } from "@/lib/live";
import { cn, deviceColor, sevStyle, titleCase } from "@/lib/utils";
import { Button, Card, CardHeader, CountUp, EmptyState, Gauge, SeverityBadge, Stat, StatusDot, Tabs } from "@/components/ui";
import VideoTile from "@/components/VideoTile";
import { HIDDEN } from "@/components/layout/nav";
import MapView from "@/components/MapView";
import EventItem from "@/components/EventItem";

const CAT_COLORS: Record<string, string> = { person: "#fbbf24", action: "#22d3ee", anomaly: "#ef4444", interaction: "#a78bfa", imu: "#34d399", geofence: "#fb923c", gps: "#60a5fa", fusion: "#f472b6", system: "#94a3b8" };
const tooltipStyle = { background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8, fontSize: 12 };

export default function OverviewPage() {
  useTick(15000);
  const devices = useLive((s) => s.devices);
  const online = useLive((s) => s.online);
  const liveEvents = useLive((s) => s.events);
  const frameStats = useLive((s) => s.frameStats);
  const gps = useLive((s) => s.gps);
  const imu = useLive((s) => s.imu);
  const nav = useNavigate();
  const { user } = useAuth();
  const [hideSetup, setHideSetup] = useState(localStorage.getItem("cc.setupHidden") === "1");
  const setup = useSetupSteps(isAdmin(user) && !hideSetup);
  const devicesLoaded = useLive((s) => s.devicesLoaded);
  useEffect(() => { // very first sign-in of an admin on an empty system: open the setup guide
    if (!HIDDEN.has("/setup") && isAdmin(user) && devicesLoaded && devices.length === 0 && !localStorage.getItem("cc.setupSeen")) nav("/setup");
  }, [devicesLoaded]); // eslint-disable-line react-hooks/exhaustive-deps
  const since = useMemo(() => new Date(Date.now() - 24 * 3600e3).toISOString(), []);
  const { data: history = [] } = useApi<EventRow[]>(`/api/events?since=${encodeURIComponent(since)}&limit=1000`, [liveEvents.length > 0 ? Math.floor(liveEvents.length / 10) : 0]);
  const { data: recs = [] } = useApi<Recording[]>("/api/recordings?limit=200");
  const { data: persons = [] } = useApi<Person[]>("/api/persons");
  const counts = useLive((s) => s.counts);
  const updates = useLive((s) => s.updates);
  const store = useLiveStore();
  const operate = canOperate(user);
  const [feedTab, setFeedTab] = useState<"priority" | "feed">("priority");
  const { data: priorityRaw = [], reload: reloadPriority } = useApi<EventRow[]>("/api/events?alert=true&case_status=new,acknowledged,investigating&min_severity=medium&limit=60", [counts?.active, counts?.unacknowledged]);

  // merge REST history (last 24 h) with live events not yet persisted in the fetched list
  const events = useMemo(() => {
    const ids = new Set(history.map((e) => e.id));
    return [...liveEvents.filter((e) => !ids.has(e.id)), ...history];
  }, [history, liveEvents]);
  const alerts = events.filter((e) => e.alert);
  const openAlerts = alerts.filter((e) => !e.acknowledged_at);
  const critical = openAlerts.filter((e) => e.severity === "critical" || e.severity === "high");
  const peopleNow = Object.entries(frameStats).filter(([id]) => online.has(+id)).reduce((n, [, s]) => n + s.people, 0);
  const liveDevices = devices.filter((d) => online.has(d.id) && isCamera(d));
  const name = (id: number | null) => devices.find((d) => d.id === id)?.name ?? `Device ${id}`;

  const hourly = useMemo(() => {
    const now = new Date();
    const buckets = Array.from({ length: 24 }, (_, i) => {
      const h = new Date(now.getTime() - (23 - i) * 3600e3);
      return { key: h.getHours(), label: `${String(h.getHours()).padStart(2, "0")}:00`, events: 0, alerts: 0 };
    });
    for (const e of events) {
      const age = (now.getTime() - parseTs(e.ts).getTime()) / 3600e3;
      if (age < 0 || age >= 24) continue;
      const b = buckets[23 - Math.floor(age)];
      if (e.alert) b.alerts++; else b.events++;
    }
    return buckets;
  }, [events]);
  const byCat = useMemo(() => {
    const m: Record<string, number> = {};
    events.forEach((e) => { m[e.category] = (m[e.category] || 0) + 1; });
    return Object.entries(m).map(([name, value]) => ({ name, value })).sort((a, b) => b.value - a.value);
  }, [events]);
  const bySev = useMemo(() => ["critical", "high", "medium", "low"].map((s) => ({ s, n: openAlerts.filter((e) => e.severity === s).length })), [openAlerts]);
  const recsToday = recs.filter((r) => Date.now() - parseTs(r.started_at).getTime() < 24 * 3600e3).length;
  const threat = threatLevel(counts);
  const SEVR: Record<string, number> = { critical: 3, high: 2, medium: 1, low: 0 };
  const priority = useMemo(() => priorityRaw.map((e) => ({ ...e, ...(updates[e.id] ?? {}) }))
    .filter((e) => e.case_status !== "resolved")
    .sort((a, b) => (SEVR[b.severity] ?? 0) - (SEVR[a.severity] ?? 0) || (a.acknowledged_at ? 1 : 0) - (b.acknowledged_at ? 1 : 0) || parseTs(b.ts).getTime() - parseTs(a.ts).getTime()), [priorityRaw, updates]); // eslint-disable-line react-hooks/exhaustive-deps
  async function ackCritical() {
    const rows = await api<EventRow[]>("/api/events?alert=true&case_status=new&min_severity=high&limit=1000");
    const out = await bulk(store, rows.map((r) => r.id), "ack");
    out?.forEach((e) => store.ackLocal(e.id));
    reloadPriority();
  }
  function recordAll() {
    const n = liveDevices.filter((d) => !frameStats[d.id]?.recording && store.send({ type: "record", device_id: d.id, action: "start" })).length;
    if (n) toast.success(`Recording started on ${n} camera${n > 1 ? "s" : ""}`); else toast("All streaming cameras are already recording");
  }

  return (
    <div className="space-y-5 p-4 lg:p-6">
      {!HIDDEN.has("/setup") && isAdmin(user) && !hideSetup && setup.loaded && !setup.complete && (
        <div className="flex flex-wrap items-center gap-3 rounded-xl border border-brand/30 bg-gradient-to-r from-brand/10 to-violet-500/5 px-4 py-3">
          <Rocket size={18} className="text-brand" aria-hidden />
          <div className="flex-1 text-sm"><b className="text-white">Finish setting up</b> <span className="text-slate-400">· {setup.done} of {setup.total} steps done. Next: {setup.steps.find((s) => !s.done)?.title}</span></div>
          <div className="hidden h-1.5 w-32 overflow-hidden rounded bg-slate-800 sm:block"><div className="h-full bg-brand" style={{ width: `${(setup.done / setup.total) * 100}%` }} /></div>
          <Link to="/setup" className="text-sm font-medium text-brand hover:underline">Open guide</Link>
          <button aria-label="Hide setup reminder" onClick={() => { localStorage.setItem("cc.setupHidden", "1"); setHideSetup(true); }} className="rounded p-1 text-slate-500 hover:text-slate-300"><X size={15} /></button>
        </div>
      )}
      {(counts?.critical_unacknowledged ?? critical.length) > 0 && critical.length > 0 && (
        <Link to="/alerts?status=new" className="flex items-center gap-3 rounded-xl border border-red-500/40 animate-fade-in bg-gradient-to-r from-red-500/15 to-transparent px-4 py-3 shadow-danger">
          <BellRing className="animate-[wiggle_1s_ease-in-out_infinite] text-red-400" size={20} />
          <div className="flex-1 text-sm"><b className="text-red-200">{counts?.critical_unacknowledged ?? critical.length} high-priority alert{(counts?.critical_unacknowledged ?? critical.length) > 1 ? "s" : ""} need attention.</b> <span className="text-red-200/70">Latest: {titleCase(critical[0].type)} on {name(critical[0].device_id)}</span></div>
          <span className="flex items-center gap-1 text-sm font-medium text-red-200">Review <ArrowRight size={15} /></span>
        </Link>
      )}

      <div className="grid gap-4 xl:grid-cols-[minmax(260px,1fr)_3fr]">
        <Card className="relative overflow-hidden p-4 animate-rise">
          <div className="pointer-events-none absolute -right-16 -top-16 h-48 w-48 rounded-full opacity-20 blur-3xl" style={{ background: threat.color }} />
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-wider text-slate-400"><GaugeIcon size={14} /> Threat level</div>
            <span className="relative flex h-2.5 w-2.5"><span className="absolute inline-flex h-full w-full animate-ping rounded-full opacity-60" style={{ background: threat.color }} /><span className="relative inline-flex h-2.5 w-2.5 rounded-full" style={{ background: threat.color }} /></span>
          </div>
          <div className="mt-3"><Gauge value={threat.score} color={threat.color} label={threat.name} sub={`${counts?.active ?? 0} active · ${counts?.unacknowledged ?? 0} unacknowledged`} /></div>
          <div className="mt-4 grid grid-cols-4 gap-1.5">
            {(["critical", "high", "medium", "low"] as const).map((sv) => (
              <Link key={sv} to={`/alerts?status=alerts`} className={cn("rounded-lg px-1 py-1.5 text-center transition hover:brightness-125", sevStyle(sv).bg)}>
                <div className={cn("font-mono text-base font-semibold", sevStyle(sv).text)}><CountUp value={counts?.by_severity?.[sv] ?? 0} /></div>
                <div className="text-[9px] uppercase tracking-wider text-slate-400">{sv}</div>
              </Link>
            ))}
          </div>
        </Card>
        <div className="grid content-start gap-4">
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <Stat to="/alerts?status=new" label="Needs action" value={counts?.unacknowledged ?? openAlerts.length} icon={<Siren size={19} />} tone={(counts?.unacknowledged ?? 0) ? "red" : "green"}
              hint={counts?.oldest_unacknowledged ? `oldest waiting ${timeAgo(counts.oldest_unacknowledged).replace(" ago", "")}` : "queue is clear"} spark={hourly.map((h) => h.alerts)} />
            <Stat to="/devices" label="Devices online" value={online.size} icon={<Radio size={19} />} tone="green" hint={`of ${devices.length} · ${liveDevices.length} streaming video`} style={{ animationDelay: "60ms" }} />
            <Stat to="/live" label="People in view" value={peopleNow} icon={<Users size={19} />} tone="brand" hint="across live cameras" style={{ animationDelay: "120ms" }} />
            <Stat to="/alerts?status=all" label="Events · 24 h" value={events.length} icon={<Activity size={19} />} tone="violet" hint={`${byCat.length} categories`} spark={hourly.map((h) => h.events + h.alerts)} style={{ animationDelay: "180ms" }} />
          </div>
          <Card className="flex flex-wrap items-center gap-2 p-3 animate-rise" style={{ animationDelay: "220ms" }}>
            <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-slate-500">Quick actions</span>
            {operate && (counts?.critical_unacknowledged ?? 0) > 0 && (
              <Button size="sm" variant="danger" onClick={ackCritical}><Check size={14} /> Acknowledge {counts!.critical_unacknowledged} high-priority</Button>
            )}
            {operate && <Button size="sm" variant="outline" onClick={recordAll} disabled={!liveDevices.length}><Circle size={11} fill="#ef4444" className="text-red-500" /> Record all cameras</Button>}
            <Button size="sm" variant="outline" onClick={() => nav("/alerts?status=mine")}><UserCheck size={14} /> My alerts{counts?.mine ? ` (${counts.mine})` : ""}</Button>
            <Button size="sm" variant="outline" onClick={() => nav("/live")}><PlayCircle size={14} /> Live wall</Button>
            <Button size="sm" variant="outline" onClick={() => nav("/map")}><MapPinned size={14} /> Live map</Button>
            {!HIDDEN.has("/reports") && <Button size="sm" variant="outline" onClick={() => nav("/reports")}><BarChart3 size={14} /> Reports</Button>}
            <div className="ml-auto flex items-center gap-4 text-xs text-slate-400">
              <span className="flex items-center gap-1.5"><Timer size={13} className="text-amber-300" /> avg response <b className="font-mono text-slate-200">{fmtDuration(counts?.mtta_24h_seconds)}</b></span>
              <span className="flex items-center gap-1.5"><Film size={13} className="text-brand" /> <b className="font-mono text-slate-200">{recsToday}</b> clips today</span>
            </div>
          </Card>
        </div>
      </div>

      <div className="grid gap-5 xl:grid-cols-3">
        <Card className="xl:col-span-2 animate-rise" style={{ animationDelay: "120ms" }}>
          <CardHeader icon={<Cctv size={16} />} title="Live cameras" subtitle={`${liveDevices.length} streaming`} actions={<Link to="/live" className="text-xs text-brand hover:underline">Open live wall →</Link>} />
          <div className="p-3">
            {liveDevices.length === 0 ? (
              <EmptyState icon={<Cctv size={22} />} title="No cameras streaming" action={<Link to="/devices" className="text-sm text-brand hover:underline">Pair a phone or add a camera</Link>}>
                Open a device's sensor link or scan its QR code on a phone to start streaming.
              </EmptyState>
            ) : (
              <div className={cn("grid gap-3", liveDevices.length > 1 && "sm:grid-cols-2")}>
                {liveDevices.slice(0, 4).map((d) => <VideoTile key={d.id} deviceId={d.id} name={d.name} compact={liveDevices.length > 1} onExpand={() => nav(`/live?device=${d.id}`)} />)}
              </div>
            )}
          </div>
        </Card>

        <Card className="flex flex-col animate-rise" style={{ animationDelay: "180ms" }}>
          <CardHeader icon={<BellRing size={16} />} title={feedTab === "priority" ? "Priority queue" : "Live activity"} subtitle={feedTab === "priority" ? "Open alerts, most severe first" : "Real-time events and alerts"}
            actions={<Tabs value={feedTab} onChange={setFeedTab} tabs={[{ value: "priority", label: "Priority", count: priority.length || undefined }, { value: "feed", label: "Feed" }]} />} />
          <div className="max-h-[460px] min-h-[260px] flex-1 space-y-0.5 overflow-y-auto p-2">
            {feedTab === "priority" ? (
              priority.length === 0 ? <div className="grid h-full place-items-center py-12 text-center text-sm text-slate-500"><div><Check className="mx-auto mb-2 text-emerald-400" />No open alerts above low severity.</div></div>
              : priority.slice(0, 12).map((e) => (
                <div key={e.id} className="group flex items-center gap-2 rounded-lg border border-transparent px-2 py-2 transition hover:border-line hover:bg-white/[.025]">
                  <span className="h-8 w-1 shrink-0 rounded" style={{ background: sevStyle(e.severity).hex }} />
                  <button onClick={() => nav(`/alerts?event=${e.id}`)} className="min-w-0 flex-1 text-left">
                    <div className="flex items-center gap-2"><span className="truncate text-sm font-medium text-slate-100">{titleCase(e.type)}</span><SeverityBadge severity={e.severity} /></div>
                    <div className="mt-0.5 flex items-center gap-2 truncate text-xs text-slate-500">{name(e.device_id)} · {timeAgo(e.ts)} <CaseStatusBadge ev={e} className="scale-90" /></div>
                  </button>
                  {operate && <AssignMenu ev={e} compact />}
                  {operate && !e.acknowledged_at && <Button size="sm" variant="outline" className="opacity-80 group-hover:opacity-100" onClick={() => bulk(store, [e.id], "ack").then(() => { store.ackLocal(e.id); reloadPriority(); })}><Check size={13} /></Button>}
                </div>
              ))
            ) : (
              <>
                {events.length === 0 && <div className="py-12 text-center text-sm text-slate-500">No events in the last 24 hours.</div>}
                {events.slice(0, 40).map((e) => <EventItem key={e.id} e={e} compact deviceName={name(e.device_id)} onClick={() => nav(`/alerts?event=${e.id}`)} />)}
              </>
            )}
          </div>
        </Card>
      </div>

      <div className="grid gap-5 xl:grid-cols-3">
        <Card className="overflow-hidden xl:col-span-2">
          <CardHeader icon={<Radio size={16} />} title="Field units" subtitle="GPS positions and trails" actions={<Link to="/map" className="text-xs text-brand hover:underline">Open map →</Link>} />
          <div className="h-[320px]"><MapView devices={devices} online={online} gps={gps} events={alerts.slice(0, 50)} /></div>
        </Card>
        <Card>
          <CardHeader icon={<Activity size={16} />} title="Unit status" subtitle="Wearable motion state" />
          <div className="divide-y divide-line/60">
            {devices.length === 0 && <div className="py-10 text-center text-sm text-slate-500">No devices registered.</div>}
            {devices.slice(0, 7).map((d) => {
              const last = imu[d.id]?.[imu[d.id].length - 1];
              const fs = frameStats[d.id];
              return (
                <Link key={d.id} to={`/sensors?device=${d.id}`} className="flex items-center gap-3 px-4 py-2.5 hover:bg-white/[.02]">
                  <StatusDot online={online.has(d.id)} />
                  <span className="h-2 w-2 rounded-full" style={{ background: deviceColor(d.id) }} />
                  <span className="flex-1 truncate text-sm text-slate-200">{d.name}</span>
                  {fs && online.has(d.id) && <span className="text-xs text-slate-500">{fs.people} ppl</span>}
                  <span className={cn("rounded-md px-2 py-0.5 text-xs", last?.state === "fall" || last?.state === "falling" ? "bg-red-500/15 text-red-300" : "bg-slate-800 text-slate-300")}>
                    {online.has(d.id) ? titleCase((last as { activity?: string } | undefined)?.activity ?? last?.state ?? "—") : "offline"}
                  </span>
                </Link>
              );
            })}
          </div>
        </Card>
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader icon={<Activity size={16} />} title="Activity, last 24 hours" subtitle="Events vs alerts per hour" />
          <div className="h-56 p-3">
            <ResponsiveContainer>
              <BarChart data={hourly} margin={{ left: -20, right: 8, top: 8 }}>
                <XAxis dataKey="label" tick={{ fill: "#64748b", fontSize: 10 }} stroke="#1e293b" interval={2} />
                <YAxis tick={{ fill: "#64748b", fontSize: 10 }} stroke="#1e293b" allowDecimals={false} />
                <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "rgba(255,255,255,.03)" }} />
                <Bar dataKey="events" stackId="a" fill="#22d3ee" fillOpacity={0.7} name="Events" />
                <Bar dataKey="alerts" stackId="a" fill="#ef4444" radius={[3, 3, 0, 0]} name="Alerts" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card>
          <CardHeader icon={<ScanFace size={16} />} title="Breakdown" subtitle="By category · open alerts by severity" />
          <div className="flex items-center gap-2 p-3">
            <div className="h-40 w-40 shrink-0">
              {byCat.length ? (
                <ResponsiveContainer>
                  <PieChart>
                    <Pie data={byCat} dataKey="value" nameKey="name" innerRadius={42} outerRadius={68} paddingAngle={2} stroke="none">
                      {byCat.map((c) => <Cell key={c.name} fill={CAT_COLORS[c.name] ?? "#64748b"} />)}
                    </Pie>
                    <Tooltip contentStyle={tooltipStyle} />
                  </PieChart>
                </ResponsiveContainer>
              ) : <div className="grid h-full place-items-center text-xs text-slate-500">No data</div>}
            </div>
            <div className="min-w-0 flex-1 space-y-1.5">
              {byCat.slice(0, 6).map((c) => (
                <div key={c.name} className="flex items-center gap-2 text-xs">
                  <span className="h-2 w-2 rounded-sm" style={{ background: CAT_COLORS[c.name] ?? "#64748b" }} />
                  <span className="flex-1 text-slate-300">{titleCase(c.name)}</span><span className="font-mono text-slate-400">{c.value}</span>
                </div>
              ))}
            </div>
          </div>
          <div className="grid grid-cols-4 gap-2 border-t border-line p-3">
            {bySev.map(({ s, n }) => (
              <div key={s} className={cn("rounded-lg px-2 py-1.5 text-center", sevStyle(s).bg)}>
                <div className={cn("font-mono text-lg font-semibold", sevStyle(s).text)}>{n}</div>
                <div className="text-[10px] uppercase tracking-wider text-slate-400">{s}</div>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
}
