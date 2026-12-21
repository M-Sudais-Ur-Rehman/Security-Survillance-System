import { memo, useEffect, useMemo, useState } from "react";
import { toast } from "sonner";
import { useSearchParams } from "react-router-dom";
import { Area, AreaChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Activity, BatteryMedium, Compass, Footprints, Gauge, Route as RouteIcon, Ruler, Smartphone, Tag, Timer, UserRound } from "lucide-react";
import { api, ApiError, hasSensors, parseTs, patch, Person, post, TrackPoint } from "@/lib/api";
import { canOperate, useAuth } from "@/lib/auth";
import { useApi, useInterval } from "@/lib/hooks";
import { ImuPoint, useLive, useLiveStore } from "@/lib/live";
import { cn, deviceColor, titleCase } from "@/lib/utils";
import { Button, Card, CardHeader, EmptyState, Field, PageHeader, Select, StatusDot } from "@/components/ui";
import ImuChart, { AxisChart } from "@/components/ImuChart";

type Ext = ImuPoint & { activity?: string; activity_conf?: number; probs?: Record<string, number>; posture?: string; cadence_spm?: number; model?: string };
const DANGER = new Set(["fall", "falling"]); // only a fall is highlighted; lying down is a normal activity
const tooltipStyle = { background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8, fontSize: 12 };

function Tilt({ o }: { o?: { alpha: number; beta: number; gamma: number } }) {
  return (
    <div className="grid h-36 place-items-center [perspective:500px]">
      <div className="relative h-24 w-12 rounded-xl border-2 border-brand/70 bg-brand/10 shadow-glow transition-transform duration-200"
        style={{ transform: o ? `rotateX(${o.beta}deg) rotateY(${o.gamma}deg) rotateZ(${-o.alpha}deg)` : "none" }}>
        <div className="absolute left-1/2 top-1.5 h-1 w-4 -translate-x-1/2 rounded bg-brand/70" />
      </div>
    </div>
  );
}

const HAR_LABELS = ["standing", "sitting", "lying", "walking", "running", "upstairs", "downstairs", "jumping", "fall", "cycling", "picking_up", "getting_up"];

/** Label the wearable's recent signal for the HAR training set (sensor branch: POST /api/sensors/{id}/label). */
function LabelWindow({ id }: { id: number }) {
  const [label, setLabel] = useState("walking");
  const [secs, setSecs] = useState(10);
  const [busy, setBusy] = useState(false);
  async function save() {
    setBusy(true);
    const end = Date.now() / 1000;
    try {
      await post(`/api/sensors/${id}/label`, { label, start: end - secs, end });
      toast.success(`Saved last ${secs}s as "${titleCase(label)}"`, { description: "Added to the wearable training set." });
    } catch (e) {
      toast.error([404, 405].includes((e as ApiError).status) && !(e as Error).message.includes("signal") ? "Wearable labelling needs the sensor-fusion update on the server" : (e as Error).message);
    } finally { setBusy(false); }
  }
  return (
    <Card>
      <CardHeader icon={<Tag size={16} />} title="Label recent motion" subtitle="Tell the activity model what the wearer was just doing" />
      <div className="flex flex-wrap items-end gap-3 p-4">
        <Field label="Activity" className="w-40"><Select value={label} onChange={(e) => setLabel(e.target.value)}>{HAR_LABELS.map((l) => <option key={l} value={l}>{titleCase(l)}</option>)}</Select></Field>
        <Field label="Window" className="w-32"><Select value={secs} onChange={(e) => setSecs(+e.target.value)}>{[5, 10, 20, 30, 60].map((n) => <option key={n} value={n}>Last {n}s</option>)}</Select></Field>
        <Button variant="primary" onClick={save} loading={busy}>Save sample</Button>
      </div>
    </Card>
  );
}

function Metric({ icon, label, value, sub }: { icon: React.ReactNode; label: string; value: React.ReactNode; sub?: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-line bg-bg-soft/60 p-3">
      <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500">{icon}{label}</div>
      <div className="mt-1 font-mono text-lg text-white">{value}</div>
      {sub && <div className="text-[11px] text-slate-500">{sub}</div>}
    </div>
  );
}

/** Live wearable state from the sensor-fusion server (GET /api/sensors/{id}/state). */
interface WearState { person_id: number | null; person_name: string | null; route_id: number | null; odometer_m?: number; gps?: { route_offset_m?: number | null; zones?: string[] } | null }
interface RouteRow { id: number; name: string; corridor_m: number }

function fmtDist(m?: number | null) { return m == null ? "—" : m >= 1000 ? `${(m / 1000).toFixed(2)} km` : `${Math.round(m)} m`; }

/** Who wears this phone and which patrol route it should follow; distance walked and route deviation. */
function WearerStrip({ id }: { id: number }) {
  const { user } = useAuth();
  const store = useLiveStore();
  const online = useLive((s) => s.online.has(id));
  const [st, setSt] = useState<WearState | null>(null);
  const [unsupported, setUnsupported] = useState(false);
  const { data: persons = [] } = useApi<Person[]>("/api/persons");
  const { data: routes = [] } = useApi<RouteRow[]>("/api/routes");
  const load = () => {
    if (unsupported || !online) return;
    api<WearState>(`/api/sensors/${id}/state`).then(setSt).catch((e) => { if ([404, 405].includes((e as ApiError).status)) setUnsupported(true); });
  };
  useEffect(() => { setSt(null); setUnsupported(false); }, [id]);
  useEffect(load, [id, online]); // eslint-disable-line react-hooks/exhaustive-deps
  useInterval(load, online && !unsupported ? 5000 : null);
  if (unsupported) return null;
  async function assign(body: { person_id?: number | null; route_id?: number | null }) {
    try { await patch(`/api/sensors/devices/${id}`, body); toast.success("Assignment saved"); load(); store.refreshDevices(); }
    catch (e) { toast.error((e as Error).message); }
  }
  const off = st?.gps?.route_offset_m;
  const route = routes.find((r) => r.id === st?.route_id);
  const offRoute = off != null && route && off > route.corridor_m;
  const canEdit = canOperate(user);
  return (
    <Card className="flex flex-wrap items-end gap-4 p-4">
      <Field label={<span className="flex items-center gap-1"><UserRound size={12} /> Worn by</span>} className="min-w-44 flex-1">
        <Select value={st?.person_id ?? ""} disabled={!canEdit || !st} onChange={(e) => assign({ person_id: e.target.value ? +e.target.value : null })}>
          <option value="">Nobody assigned</option>{persons.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
        </Select>
      </Field>
      <Field label={<span className="flex items-center gap-1"><RouteIcon size={12} /> Patrol route</span>} className="min-w-44 flex-1">
        <Select value={st?.route_id ?? ""} disabled={!canEdit || !st} onChange={(e) => assign({ route_id: e.target.value ? +e.target.value : null })}>
          <option value="">No route</option>{routes.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
        </Select>
      </Field>
      <Metric icon={<Ruler size={12} />} label="Distance this session" value={fmtDist(st?.odometer_m)} />
      <div className={cn("rounded-lg border px-3 py-2", offRoute ? "border-red-500/40 bg-red-500/10" : "border-line")}>
        <div className="text-[10px] uppercase tracking-wider text-slate-500">Off route</div>
        <div className={cn("font-mono text-lg", offRoute ? "text-red-300" : "text-white")}>{route ? fmtDist(off) : "—"}</div>
        <div className="text-[11px] text-slate-500">{route ? (offRoute ? `outside the ${route.corridor_m} m corridor` : `within ${route.corridor_m} m`) : online ? "assign a route" : "offline"}</div>
      </div>
      {!!st?.gps?.zones?.length && <div className="text-xs text-slate-400">In zone: <span className="text-slate-200">{st.gps.zones.join(", ")}</span></div>}
    </Card>
  );
}

/** 30 minutes of stored samples: memoised so the live IMU stream (several updates a second) doesn't redraw it. */
const HistoryChart = memo(function HistoryChart({ data }: { data: { t: number; acc: number | null; gyro: number | null }[] }) {
  return (
    <ResponsiveContainer>
      <AreaChart data={data} margin={{ left: -18, right: 8, top: 8 }}>
        <XAxis dataKey="t" tickFormatter={(t) => new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })} tick={{ fill: "#64748b", fontSize: 10 }} stroke="#1e293b" minTickGap={50} />
        <YAxis tick={{ fill: "#64748b", fontSize: 10 }} stroke="#1e293b" />
        <Tooltip contentStyle={tooltipStyle} labelFormatter={(t) => new Date(t as number).toLocaleTimeString()} />
        <Area dataKey="acc" stroke="#22d3ee" fill="#22d3ee22" isAnimationActive={false} name="|a|" />
        <Area dataKey="gyro" stroke="#fbbf24" fill="transparent" isAnimationActive={false} name="|ω|" />
      </AreaChart>
    </ResponsiveContainer>
  );
});

function DevicePanel({ id }: { id: number }) {
  const data = (useLive((s) => s.imu[id]) || []) as Ext[];
  const online = useLive((s) => s.online.has(id));
  const gps = useLive((s) => s.gps[id]);
  const { data: track = [] } = useApi<TrackPoint[]>(`/api/devices/${id}/track?limit=1800`, [id]);
  const last = data[data.length - 1];
  const activity = last?.activity ?? last?.state ?? "unknown";
  const probs = last?.probs ? Object.entries(last.probs).sort((a, b) => b[1] - a[1]).slice(0, 6) : [];
  const g = gps?.at(-1);
  const timeline = useMemo(() => {
    const out: { state: string; t: number }[] = [];
    for (const p of data) { const s = p.activity ?? p.state; if (s && out.at(-1)?.state !== s) out.push({ state: s, t: p.t }); }
    return out.slice(-12).reverse();
  }, [data]);
  const hist = useMemo(() => track.map((p) => ({ t: parseTs(p.ts).getTime(), acc: p.acc, gyro: p.gyro })), [track]);
  const { user } = useAuth();

  return (
    <div className="space-y-5">
      <WearerStrip id={id} />
      <div className="grid gap-5 xl:grid-cols-3">
        <Card className={cn("relative overflow-hidden p-5", DANGER.has(activity) && "border-rose-500/40")}>
          <div className="text-xs uppercase tracking-wider text-slate-400">Current activity</div>
          <div className={cn("mt-2 text-3xl font-semibold", DANGER.has(activity) ? "text-rose-300" : "text-white")}>{online ? titleCase(activity) : "Offline"}</div>
          <div className="mt-1 text-sm text-slate-400">
            {last?.activity_conf != null && `${Math.round(last.activity_conf * 100)}% confidence · `}
            {last?.posture && `posture ${last.posture} · `}{last?.model ? `${last.model} model` : "heuristic"}
          </div>
          <div className="mt-4 space-y-1.5">
            {probs.map(([k, v]) => (
              <div key={k} className="flex items-center gap-2 text-xs">
                <span className="w-20 truncate text-slate-400">{titleCase(k)}</span>
                <div className="h-1.5 flex-1 overflow-hidden rounded bg-slate-800"><div className={cn("h-full rounded", DANGER.has(k) ? "bg-rose-400" : "bg-brand")} style={{ width: `${v * 100}%` }} /></div>
                <span className="w-9 text-right font-mono text-slate-400">{Math.round(v * 100)}%</span>
              </div>
            ))}
            {!probs.length && <div className="text-xs text-slate-500">Class probabilities appear when the wearable HAR model is running.</div>}
          </div>
        </Card>
        <Card className="p-4">
          <div className="grid grid-cols-2 gap-3">
            <Metric icon={<Gauge size={12} />} label="|accel|" value={last ? `${last.acc}` : "—"} sub="m/s²" />
            <Metric icon={<Compass size={12} />} label="|gyro|" value={last ? `${last.gyro}` : "—"} sub="°/s" />
            <Metric icon={<Footprints size={12} />} label="Steps" value={last?.steps ?? "—"} sub={last?.cadence_spm ? `${Math.round(last.cadence_spm)} steps/min` : "cadence n/a"} />
            <Metric icon={<BatteryMedium size={12} />} label="Battery" value={last?.battery != null ? `${Math.round(last.battery * (last.battery <= 1 ? 100 : 1))}%` : "—"} sub={g ? `GPS ±${Math.round(g.accuracy ?? 0)} m` : "no GPS fix"} />
          </div>
        </Card>
        <Card>
          <CardHeader title="Orientation" subtitle={last?.orientation ? `β ${Math.round(last.orientation.beta)}° · γ ${Math.round(last.orientation.gamma)}° · α ${Math.round(last.orientation.alpha)}°` : "Device attitude (if sent)"} />
          <Tilt o={last?.orientation} />
        </Card>
      </div>

      {canOperate(user) && online && <LabelWindow id={id} />}

      <div className="grid gap-5 xl:grid-cols-2">
        <Card><CardHeader icon={<Activity size={16} />} title="Accelerometer" subtitle="x / y / z (m/s²), live" /><div className="p-2"><AxisChart deviceId={id} kind="acc" /></div></Card>
        <Card><CardHeader icon={<Compass size={16} />} title="Gyroscope" subtitle="x / y / z (°/s), live" /><div className="p-2"><AxisChart deviceId={id} kind="gyro" /></div></Card>
      </div>

      <div className="grid gap-5 xl:grid-cols-3">
        <Card className="xl:col-span-2">
          <CardHeader icon={<Timer size={16} />} title="Stored history" subtitle="1 Hz samples saved on the server (last 30 min)" />
          <div className="h-48 p-2">
            {hist.length ? <HistoryChart data={hist} /> : <div className="grid h-full place-items-center text-sm text-slate-500">No stored samples yet.</div>}
          </div>
        </Card>
        <Card>
          <CardHeader title="Activity timeline" subtitle="State changes this session" />
          <div className="max-h-52 overflow-y-auto p-3">
            {timeline.length === 0 && <div className="py-6 text-center text-sm text-slate-500">No data yet.</div>}
            {timeline.map((s, i) => (
              <div key={i} className="flex items-center gap-3 border-l border-line py-1.5 pl-3">
                <span className={cn("-ml-[17px] h-2 w-2 rounded-full", DANGER.has(s.state) ? "bg-rose-400" : "bg-brand")} />
                <span className="flex-1 text-sm text-slate-200">{titleCase(s.state)}</span>
                <span className="font-mono text-[11px] text-slate-500">{new Date(s.t).toLocaleTimeString([], { hour12: false })}</span>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
}

export default function SensorsPage() {
  const allDevices = useLive((s) => s.devices);
  const devices = useMemo(() => allDevices.filter(hasSensors), [allDevices]);
  const online = useLive((s) => s.online);
  const imu = useLive((s) => s.imu);
  const [params, setParams] = useSearchParams();
  const asked = Number(params.get("device"));
  const sel = devices.some((d) => d.id === asked) ? asked : devices.find((d) => online.has(d.id))?.id ?? devices[0]?.id;

  return (
    <div className="p-4 lg:p-6">
      <PageHeader title="Wearables" subtitle="Accelerometer, gyroscope and activity recognition per unit" icon={<Activity size={20} />} />
      {devices.length === 0 ? (
        <EmptyState icon={<Smartphone size={22} />} title="No devices yet">Pair a phone on the Devices page; its motion sensors stream here automatically.</EmptyState>
      ) : (
        <>
          <div className="mb-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            {devices.map((d) => {
              const last = imu[d.id]?.at(-1) as Ext | undefined;
              const act = last?.activity ?? last?.state;
              return (
                <button key={d.id} onClick={() => setParams({ device: String(d.id) })}
                  className={cn("rounded-xl border p-3 text-left transition", sel === d.id ? "border-brand/50 bg-brand/5 shadow-glow" : "border-line bg-bg-panel/60 hover:border-line-strong")}>
                  <div className="flex items-center gap-2">
                    <StatusDot online={online.has(d.id)} />
                    <span className="h-2 w-2 rounded-full" style={{ background: deviceColor(d.id) }} />
                    <span className="flex-1 truncate text-sm font-medium text-white">{d.name}</span>
                    <span className={cn("text-xs", act && DANGER.has(act) ? "text-rose-300" : "text-slate-400")}>{online.has(d.id) && act ? titleCase(act) : online.has(d.id) ? "—" : "offline"}</span>
                  </div>
                  <div className="-mx-1 mt-1"><ImuChart deviceId={d.id} height={48} /></div>
                </button>
              );
            })}
          </div>
          {sel && <DevicePanel key={sel} id={sel} />}
        </>
      )}
    </div>
  );
}
