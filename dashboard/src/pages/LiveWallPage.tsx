import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ArrowLeft, Cctv, Circle, Grid2x2, Grid3x3, LayoutGrid, Pause, Play, Square, Tag } from "lucide-react";
import { toast } from "sonner";
import { isCamera, LabelSet, post } from "@/lib/api";
import { canOperate, useAuth } from "@/lib/auth";
import { useApi } from "@/lib/hooks";
import { go, useLive, useLiveStore } from "@/lib/live";
import { usePrefs } from "@/lib/prefs";
import { cn, DEFAULT_LABELS, titleCase } from "@/lib/utils";
import { Button, Card, CardHeader, EmptyState, Field, Menu, MenuItem, MenuLabel, PageHeader, Select, Switch, Tabs } from "@/components/ui";
import VideoTile from "@/components/VideoTile";
import ImuChart from "@/components/ImuChart";
import EventItem from "@/components/EventItem";

const LAYOUTS = [
  { value: "0", label: <LayoutGrid size={14} /> },
  { value: "1", label: <Square size={14} /> },
  { value: "2", label: <Grid2x2 size={14} /> },
  { value: "3", label: <Grid3x3 size={14} /> },
  { value: "4", label: "4×4" },
] as const;

function LabelRecorder({ deviceId }: { deviceId: number }) {
  const { data: labels } = useApi<LabelSet>("/api/actions/labels");
  const set = labels ?? DEFAULT_LABELS;
  const [task, setTask] = useState<"action" | "interaction">("action");
  const [label, setLabel] = useState("");
  const [seconds, setSeconds] = useState(5);
  const [busy, setBusy] = useState(false);
  const stats = useLive((s) => s.frameStats[deviceId]);
  const lab = stats?.labeling;
  async function start() {
    setBusy(true);
    try {
      await post("/api/actions/record", { device_id: deviceId, task, label: label || set[task][0], seconds, delay: 3 });
      toast.success("Labelled recording scheduled", { description: "Countdown 3 s, then perform the action in front of the camera." });
    } catch (e) { toast.error("Could not start labelled recording", { description: (e as Error).message }); }
    finally { setBusy(false); }
  }
  return (
    <Card>
      <CardHeader icon={<Tag size={16} />} title="Record training sample" subtitle="Teach the model a new example of an action" />
      <div className="grid grid-cols-2 gap-3 p-4">
        <Field label="Task"><Select value={task} onChange={(e) => { setTask(e.target.value as "action"); setLabel(""); }}><option value="action">Action (1 person)</option><option value="interaction">Interaction (2 people)</option></Select></Field>
        <Field label="Label"><Select value={label} onChange={(e) => setLabel(e.target.value)}>{set[task].map((l) => <option key={l} value={l}>{titleCase(l)}</option>)}</Select></Field>
        <Field label="Duration (s)"><Select value={seconds} onChange={(e) => setSeconds(+e.target.value)}>{[3, 5, 8, 10, 15].map((s) => <option key={s}>{s}</option>)}</Select></Field>
        <div className="flex items-end"><Button variant="primary" className="w-full" onClick={start} loading={busy} disabled={!!lab && lab.state !== "done"}>Start</Button></div>
        {lab && <div className="col-span-2 rounded-lg bg-violet-500/10 px-3 py-2 text-xs text-violet-200">{lab.state === "done" ? `Saved ${lab.count} sample(s) of ${titleCase(lab.label)}` : `${titleCase(lab.state)}: ${titleCase(lab.label)} · ${Math.ceil(lab.remaining)} s`}</div>}
      </div>
    </Card>
  );
}

function Focus({ id }: { id: number }) {
  const devices = useLive((s) => s.devices);
  const events = useLive((s) => s.events);
  const imu = useLive((s) => s.imu[id]);
  const stats = useLive((s) => s.frameStats[id]);
  const link = useLive((s) => Object.values(s.links).find((l) => l.camera_id === id));
  const { user } = useAuth();
  const d = devices.find((x) => x.id === id);
  const evs = useMemo(() => events.filter((e) => e.device_id === id).slice(0, 25), [events, id]);
  const last = imu?.[imu.length - 1];
  if (!d) return <EmptyState title="Device not found" action={<Link to="/live" className="text-brand">Back to wall</Link>} />;
  return (
    <div className="grid gap-5 xl:grid-cols-[1fr_380px]">
      <div className="space-y-4">
        <VideoTile deviceId={id} name={d.name} zoomable />
        <p className="-mt-2 text-xs text-slate-500">Scroll on the picture to zoom in, drag to pan, double-click to reset.</p>
        <div className="grid gap-4 md:grid-cols-3">
          <Card className="p-4"><div className="text-xs uppercase tracking-wider text-slate-400">People in view</div><div className="mt-1 font-mono text-2xl text-white">{stats?.people ?? 0}</div></Card>
          <Card className="p-4"><div className="text-xs uppercase tracking-wider text-slate-400">Actions seen</div><div className="mt-1 truncate text-sm text-white">{stats?.actions?.map(titleCase).join(", ") || "—"}</div></Card>
          <Card className="p-4"><div className="text-xs uppercase tracking-wider text-slate-400">Stream</div><div className="mt-1 font-mono text-sm text-white">{stats?.fps ?? 0} fps · {stats?.latency ?? "-"} ms</div></Card>
        </div>
      </div>
      <div className="space-y-4">
        <Card>
          <CardHeader title="Wearable IMU" subtitle={last ? `${titleCase((last as { activity?: string }).activity ?? last.state)} · |a| ${last.acc} m/s² · |ω| ${last.gyro} °/s` : "No IMU data"}
            actions={<Link to={`/sensors?device=${id}`} className="text-xs text-brand hover:underline">Details →</Link>} />
          <div className="p-2"><ImuChart deviceId={id} height={110} /></div>
          {link && <div className="border-t border-line px-4 py-2 text-xs text-slate-400">Linked wearable #{link.wearable_id} → track #{link.track_id} ({link.method}, {Math.round(link.score * 100)}%)</div>}
        </Card>
        {canOperate(user) && <LabelRecorder deviceId={id} />}
        <Card>
          <CardHeader title="Recent events" subtitle={d.name} />
          <div className="max-h-80 space-y-0.5 overflow-y-auto p-2">
            {evs.length === 0 && <div className="py-6 text-center text-sm text-slate-500">Nothing yet this session.</div>}
            {evs.map((e) => <EventItem key={e.id} e={e} compact deviceName={d.name} onClick={() => go(`/alerts?event=${e.id}`)} />)}
          </div>
        </Card>
      </div>
    </div>
  );
}

export default function LiveWallPage() {
  const [params, setParams] = useSearchParams();
  const focus = params.get("device");
  const allDevices = useLive((s) => s.devices);
  const devices = useMemo(() => allDevices.filter(isCamera), [allDevices]);
  const online = useLive((s) => s.online);
  const [prefs, setPrefs] = usePrefs();
  const [showOffline, setShowOffline] = useState(false);
  const shown = devices.filter((d) => showOffline || online.has(d.id));
  const n = shown.length;
  const cols = prefs.gridColumns || (n <= 1 ? 1 : n <= 4 ? 2 : n <= 9 ? 3 : 4);
  const colClass = { 1: "grid-cols-1", 2: "md:grid-cols-2", 3: "md:grid-cols-2 xl:grid-cols-3", 4: "md:grid-cols-3 xl:grid-cols-4" }[cols];
  const { user } = useAuth();
  const store = useLiveStore();
  const frameStats = useLive((s) => s.frameStats);
  // Camera tour: cycle through the streaming cameras full-size, like a guard-room spot monitor.
  const [tour, setTour] = useState<{ every: number; idx: number; paused: boolean } | null>(null);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    if (!tour || tour.paused || n < 1) return;
    setTick(0);
    const t = setInterval(() => setTick((x) => { if (x + 1 >= tour.every * 10) { setTour((tt) => tt && { ...tt, idx: (tt.idx + 1) % Math.max(1, n) }); return 0; } return x + 1; }), 100);
    return () => clearInterval(t);
  }, [tour?.every, tour?.paused, tour?.idx, n]); // eslint-disable-line react-hooks/exhaustive-deps
  const recordingCount = shown.filter((d) => frameStats[d.id]?.recording).length;
  function recordAll(start: boolean) {
    const targets = shown.filter((d) => online.has(d.id) && !!frameStats[d.id]?.recording !== start);
    const sent = targets.filter((d) => store.send({ type: "record", device_id: d.id, action: start ? "start" : "stop" })).length;
    if (sent) toast.success(start ? `Recording started on ${sent} camera${sent > 1 ? "s" : ""}` : `Stopped ${sent} recording${sent > 1 ? "s" : ""}`);
    else toast(start ? "Every streaming camera is already recording" : "Nothing is recording");
  }

  if (focus) {
    const d = devices.find((x) => x.id === +focus);
    return (
      <div className="p-4 lg:p-6">
        <PageHeader title={d?.name ?? "Camera"} subtitle="Focused camera view" icon={<Cctv size={20} />}
          actions={<Button variant="outline" size="sm" onClick={() => setParams({})}><ArrowLeft size={14} /> Back to wall</Button>} />
        <Focus id={+focus} />
      </div>
    );
  }
  return (
    <div className="p-4 lg:p-6">
      <PageHeader title="Live Wall" subtitle={`${devices.filter((d) => online.has(d.id)).length} of ${devices.length} cameras streaming`} icon={<Cctv size={20} />}
        actions={<>
          {canOperate(user) && n > 0 && (
            <Button size="sm" variant={recordingCount ? "danger" : "outline"} onClick={() => recordAll(!recordingCount)}>
              {recordingCount ? <><Square size={12} fill="currentColor" /> Stop {recordingCount} recording{recordingCount > 1 ? "s" : ""}</> : <><Circle size={12} fill="#ef4444" className="text-red-500" /> Record all</>}
            </Button>
          )}
          {n > 1 && (tour ? (
            <div className="flex items-center gap-1 rounded-lg border border-brand/40 bg-brand/10 p-0.5">
              <Button size="sm" variant="ghost" onClick={() => setTour({ ...tour, paused: !tour.paused })} aria-label={tour.paused ? "Resume tour" : "Pause tour"}>{tour.paused ? <Play size={13} /> : <Pause size={13} />}</Button>
              <span className="px-1 font-mono text-xs text-brand">{tour.idx + 1}/{n}</span>
              <Button size="sm" variant="ghost" onClick={() => setTour(null)}>End tour</Button>
            </div>
          ) : (
            <Menu trigger={() => <Button size="sm" variant="outline"><Play size={13} /> Tour</Button>}>
              {(close) => <><MenuLabel>Cycle cameras full-screen every</MenuLabel>{[5, 10, 20, 30].map((s) => <MenuItem key={s} onClick={() => { close(); setTour({ every: s, idx: 0, paused: false }); }}>{s} seconds</MenuItem>)}</>}
            </Menu>
          ))}
          <Switch checked={prefs.showBoxes} onChange={(v) => setPrefs({ showBoxes: v })} label="Boxes" />
          <Switch checked={prefs.showSkeleton} onChange={(v) => setPrefs({ showSkeleton: v })} label="Skeleton" />
          <Switch checked={showOffline} onChange={setShowOffline} label="Offline" />
          <Tabs value={String(prefs.gridColumns)} onChange={(v) => setPrefs({ gridColumns: +v as 0 })} tabs={LAYOUTS.map((l) => ({ value: l.value, label: l.label }))} />
        </>} />
      {n === 0 ? (
        <EmptyState icon={<Cctv size={22} />} title="No cameras streaming" action={<Link to="/devices"><Button variant="primary">Pair a device</Button></Link>}>
          Register a phone on the Devices page and scan its QR code, or add an IP/USB camera.
        </EmptyState>
      ) : tour && shown[tour.idx % n] ? (
        <div className="relative">
          <VideoTile key={shown[tour.idx % n].id} deviceId={shown[tour.idx % n].id} name={shown[tour.idx % n].name} zoomable className="animate-fade-in" onExpand={() => { setTour(null); setParams({ device: String(shown[tour.idx % n].id) }); }} />
          <div className="mt-2 h-1 overflow-hidden rounded bg-slate-800"><div className="h-full bg-brand transition-[width] duration-100 ease-linear" style={{ width: `${(tick / (tour.every * 10)) * 100}%` }} /></div>
          <div className="mt-3 flex gap-2 overflow-x-auto pb-1">
            {shown.map((d, i) => (
              <button key={d.id} onClick={() => setTour({ ...tour, idx: i })} className={cn("shrink-0 rounded-lg border px-3 py-1.5 text-xs transition", i === tour.idx % n ? "border-brand bg-brand/15 text-white" : "border-line text-slate-400 hover:text-white")}>{d.name}</button>
            ))}
          </div>
        </div>
      ) : (
        <div className={cn("grid gap-3", colClass)}>
          {shown.map((d, i) => <div key={d.id} className="animate-rise" style={{ animationDelay: `${i * 60}ms` }}><VideoTile deviceId={d.id} name={d.name} compact={cols >= 3} zoomable={cols === 1} onExpand={() => setParams({ device: String(d.id) })} /></div>)}
        </div>
      )}
    </div>
  );
}
