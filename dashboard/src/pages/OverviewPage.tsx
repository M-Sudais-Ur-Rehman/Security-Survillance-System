import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Bar, BarChart, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Activity, ArrowRight, BellRing, Cctv, Film, Radio, Rocket, ScanFace, Users, X } from "lucide-react";
import { isAdmin, useAuth } from "@/lib/auth";
import { useSetupSteps } from "@/lib/setup";
import { EventRow, isCamera, parseTs, Recording, Person } from "@/lib/api";
import { useApi, useTick } from "@/lib/hooks";
import { useLive } from "@/lib/live";
import { cn, deviceColor, sevStyle, titleCase } from "@/lib/utils";
import { Card, CardHeader, EmptyState, Stat, StatusDot } from "@/components/ui";
import VideoTile from "@/components/VideoTile";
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
    if (isAdmin(user) && devicesLoaded && devices.length === 0 && !localStorage.getItem("cc.setupSeen")) nav("/setup");
  }, [devicesLoaded]); // eslint-disable-line react-hooks/exhaustive-deps
  const since = useMemo(() => new Date(Date.now() - 24 * 3600e3).toISOString(), []);
  const { data: history = [] } = useApi<EventRow[]>(`/api/events?since=${encodeURIComponent(since)}&limit=1000`, [liveEvents.length > 0 ? Math.floor(liveEvents.length / 10) : 0]);
  const { data: recs = [] } = useApi<Recording[]>("/api/recordings?limit=200");
  const { data: persons = [] } = useApi<Person[]>("/api/persons");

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

  return (
    <div className="space-y-5 p-4 lg:p-6">
      {isAdmin(user) && !hideSetup && setup.loaded && !setup.complete && (
        <div className="flex flex-wrap items-center gap-3 rounded-xl border border-brand/30 bg-gradient-to-r from-brand/10 to-violet-500/5 px-4 py-3">
          <Rocket size={18} className="text-brand" aria-hidden />
          <div className="flex-1 text-sm"><b className="text-white">Finish setting up</b> <span className="text-slate-400">· {setup.done} of {setup.total} steps done. Next: {setup.steps.find((s) => !s.done)?.title}</span></div>
          <div className="hidden h-1.5 w-32 overflow-hidden rounded bg-slate-800 sm:block"><div className="h-full bg-brand" style={{ width: `${(setup.done / setup.total) * 100}%` }} /></div>
          <Link to="/setup" className="text-sm font-medium text-brand hover:underline">Open guide</Link>
          <button aria-label="Hide setup reminder" onClick={() => { localStorage.setItem("cc.setupHidden", "1"); setHideSetup(true); }} className="rounded p-1 text-slate-500 hover:text-slate-300"><X size={15} /></button>
        </div>
      )}
      {critical.length > 0 && (
        <Link to="/alerts?status=open" className="flex items-center gap-3 rounded-xl border border-red-500/40 bg-gradient-to-r from-red-500/15 to-transparent px-4 py-3 shadow-danger">
          <BellRing className="animate-[wiggle_1s_ease-in-out_infinite] text-red-400" size={20} />
          <div className="flex-1 text-sm"><b className="text-red-200">{critical.length} high-priority alert{critical.length > 1 ? "s" : ""} need attention.</b> <span className="text-red-200/70">Latest: {titleCase(critical[0].type)} on {name(critical[0].device_id)}</span></div>
          <span className="flex items-center gap-1 text-sm font-medium text-red-200">Review <ArrowRight size={15} /></span>
        </Link>
      )}

      <div className="grid grid-cols-2 gap-4 xl:grid-cols-5">
        <Stat label="Devices online" value={<>{online.size}<span className="text-base text-slate-500">/{devices.length}</span></>} icon={<Radio size={19} />} tone="green" hint={`${liveDevices.length ? liveDevices.map((d) => d.name).slice(0, 2).join(", ") : "none streaming"}`} />
        <Stat label="Open alerts" value={openAlerts.length} icon={<BellRing size={19} />} tone={openAlerts.length ? "red" : "brand"} hint={`${alerts.length} alerts in 24 h`} />
        <Stat label="People in view" value={peopleNow} icon={<Users size={19} />} tone="brand" hint="across live cameras" />
        <Stat label="Events · 24 h" value={events.length} icon={<Activity size={19} />} tone="violet" hint={`${byCat.length} categories`} />
        <Stat label="Recordings · 24 h" value={recsToday} icon={<Film size={19} />} tone="amber" hint={`${persons.length} enrolled people`} />
      </div>

      <div className="grid gap-5 xl:grid-cols-3">
        <Card className="xl:col-span-2">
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

        <Card className="flex flex-col">
          <CardHeader icon={<BellRing size={16} />} title="Live activity" subtitle="Real-time events and alerts" actions={<Link to="/alerts" className="text-xs text-brand hover:underline">All →</Link>} />
          <div className="max-h-[460px] min-h-[260px] flex-1 space-y-0.5 overflow-y-auto p-2">
            {events.length === 0 && <div className="py-12 text-center text-sm text-slate-500">No events in the last 24 hours.</div>}
            {events.slice(0, 40).map((e) => <EventItem key={e.id} e={e} compact deviceName={name(e.device_id)} onClick={() => nav(`/alerts?event=${e.id}`)} />)}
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
