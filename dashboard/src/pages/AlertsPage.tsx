import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Bell, Check, CheckCheck, Download, FileText, Filter, MapPin, RefreshCw, Search, ThumbsDown, ThumbsUp } from "lucide-react";
import { toast } from "sonner";
import { ApiError, authUrl, EventRow, fmtTs, LabelSet, parseTs, post } from "@/lib/api";
import { canOperate, useAuth } from "@/lib/auth";
import { useApi } from "@/lib/hooks";
import { useLive, useLiveStore } from "@/lib/live";
import { cn, DEFAULT_LABELS, download, SEVERITIES, sevStyle, titleCase } from "@/lib/utils";
import { Badge, Button, Card, Drawer, EmptyState, ErrorState, Field, Input, PageHeader, Select, SeverityBadge, Tabs } from "@/components/ui";
import EventItem, { CATEGORY_ICON, describe } from "@/components/EventItem";
import MapView from "@/components/MapView";

const CATEGORIES = ["person", "action", "anomaly", "interaction", "imu", "geofence", "gps", "fusion", "system"];
type Status = "open" | "acked" | "alerts" | "all";
const REVIEWABLE = new Set(["action", "interaction", "anomaly", "imu", "fusion"]);
const SENSOR_LABELS = ["standing", "sitting", "lying", "walking", "running", "upstairs", "downstairs", "jumping", "fall", "cycling", "picking_up", "getting_up", "false_alarm"];

function Feedback({ ev, onDone }: { ev: EventRow; onDone: (e: EventRow) => void }) {
  const { data: labels } = useApi<LabelSet>("/api/actions/labels");
  const task = (ev.data?.task as "action" | "interaction") ?? (ev.category === "interaction" ? "interaction" : "action");
  // Wearable/fusion events are reviewed through the sensor thread's endpoint and HAR label set.
  const sensor = ev.category === "imu" || ev.category === "fusion";
  const list = sensor ? SENSOR_LABELS : (labels ?? DEFAULT_LABELS)[task] ?? DEFAULT_LABELS.action;
  const [wrong, setWrong] = useState(false);
  const [label, setLabel] = useState(list[0]);
  const [busy, setBusy] = useState(false);
  const fb = ev.data?.feedback;
  async function send(correct: boolean) {
    setBusy(true);
    try {
      const url = sensor ? `/api/sensors/feedback/${ev.id}` : `/api/events/${ev.id}/feedback`;
      const out = await post<EventRow>(url, { correct, label: correct && ev.category !== "anomaly" ? null : label });
      toast.success(correct ? "Confirmed. Thanks, this improves the model." : `Corrected to "${titleCase(label)}"`, { description: "Saved as a training sample." });
      onDone(out && "id" in out ? out : { ...ev, data: { ...ev.data, feedback: { correct, label: correct ? null : label } } }); setWrong(false);
    } catch (e) {
      const st = (e as ApiError).status;
      toast.error(st === 410 ? "This detection's pose data has expired, so it can't become a training sample" : [404, 405].includes(st) ? "Feedback endpoint not available on this server yet" : (e as Error).message);
    } finally { setBusy(false); }
  }
  return (
    <Card className="p-4">
      <div className="mb-2 text-sm font-semibold text-white">Was this detection correct?</div>
      {fb ? (
        <div className="text-sm text-slate-300">
          Reviewed: {fb.correct ? <Badge tone="green">correct</Badge> : <>corrected to <Badge tone="violet">{titleCase(fb.label ?? "")}</Badge></>}
          {fb.at && <span className="ml-2 text-xs text-slate-500">{fmtTs(fb.at)}</span>}
        </div>
      ) : wrong ? (
        <div className="flex flex-wrap items-end gap-2">
          <Field label="Correct label" className="min-w-40 flex-1">
            <Select value={label} onChange={(e) => setLabel(e.target.value)}>{list.map((l) => <option key={l} value={l}>{titleCase(l)}</option>)}</Select>
          </Field>
          <Button variant="primary" onClick={() => send(false)} loading={busy}>Save correction</Button>
          <Button variant="ghost" onClick={() => setWrong(false)}>Cancel</Button>
        </div>
      ) : (
        <div className="flex gap-2">
          <Button variant="success" size="sm" onClick={() => send(true)} loading={busy}><ThumbsUp size={14} /> Correct</Button>
          <Button variant="outline" size="sm" onClick={() => setWrong(true)}><ThumbsDown size={14} /> Wrong label…</Button>
        </div>
      )}
      <p className="mt-2 text-xs text-slate-500">Confirmed and corrected detections feed the retraining loop on the AI Models page.</p>
    </Card>
  );
}

export default function AlertsPage() {
  const { user } = useAuth();
  const store = useLiveStore();
  const devices = useLive((s) => s.devices);
  const liveEvents = useLive((s) => s.events);
  const [params, setParams] = useSearchParams();
  const [status, setStatus] = useState<Status>((params.get("status") as Status) || "open");
  const [f, setF] = useState({ category: "", severity: "", device: "", since: "", until: "", q: "" });
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [showFilters, setShowFilters] = useState(false);
  const [busy, setBusy] = useState(false);

  const query = useMemo(() => {
    const q = new URLSearchParams({ limit: "500" });
    if (status !== "all") q.set("alert", "true");
    if (status === "open") q.set("unacknowledged", "true");
    if (f.category) q.set("category", f.category);
    if (f.device) q.set("device_id", f.device);
    if (f.since) q.set("since", new Date(f.since).toISOString());
    if (f.until) q.set("until", new Date(f.until).toISOString());
    return q.toString();
  }, [status, f.category, f.device, f.since, f.until]);
  const { data: rows = [], setData: setRows, loading, error, reload } = useApi<EventRow[]>(`/api/events?${query}`);

  // Prepend live events that match the current filter, so the list updates without polling.
  const merged = useMemo(() => {
    const ids = new Set(rows.map((r) => r.id));
    const live = liveEvents.filter((e) => !ids.has(e.id)
      && (status === "all" || e.alert) && (status !== "open" || !e.acknowledged_at) && (status !== "acked" || e.acknowledged_at)
      && (!f.category || e.category === f.category) && (!f.device || String(e.device_id) === f.device));
    const ackMap = new Map(liveEvents.filter((e) => e.acknowledged_at).map((e) => [e.id, e.acknowledged_at]));
    return [...live, ...rows].map((r) => (ackMap.has(r.id) && !r.acknowledged_at ? { ...r, acknowledged_at: ackMap.get(r.id)! } : r));
  }, [rows, liveEvents, status, f.category, f.device]);
  const list = useMemo(() => merged.filter((e) =>
    (status !== "acked" || e.acknowledged_at) && (status !== "open" || !e.acknowledged_at)
    && (!f.severity || e.severity === f.severity)
    && (!f.q || `${e.type} ${e.category} ${e.data?.name ?? ""} ${JSON.stringify(e.data)}`.toLowerCase().includes(f.q.toLowerCase()))), [merged, status, f.severity, f.q]);

  const groups = useMemo(() => {
    const g: { day: string; items: EventRow[] }[] = [];
    for (const e of list) {
      const day = parseTs(e.ts).toLocaleDateString([], { weekday: "long", day: "numeric", month: "long" });
      if (g.at(-1)?.day !== day) g.push({ day, items: [] });
      g.at(-1)!.items.push(e);
    }
    return g;
  }, [list]);

  const openId = Number(params.get("event")) || null;
  const current = openId ? merged.find((e) => e.id === openId) ?? liveEvents.find((e) => e.id === openId) ?? null : null;
  useEffect(() => { store.markAlertsSeen(); }, [store]);
  const name = (id: number | null) => devices.find((d) => d.id === id)?.name ?? `Device ${id}`;
  const openEvent = (id: number | null) => { const p = new URLSearchParams(params); if (id) p.set("event", String(id)); else p.delete("event"); setParams(p, { replace: true }); };

  async function ack(ids: number[]) {
    setBusy(true);
    const done: number[] = [];
    for (const id of ids) {
      try { await post(`/api/events/${id}/ack`); done.push(id); store.ackLocal(id); } catch { /* keep going */ }
    }
    setBusy(false);
    const now = new Date().toISOString();
    setRows((rs) => (rs ?? []).map((r) => (done.includes(r.id) ? { ...r, acknowledged_at: now } : r)));
    setSelected(new Set());
    toast.success(`Acknowledged ${done.length} alert${done.length === 1 ? "" : "s"}`);
  }
  function exportCsv() {
    const head = ["id", "time", "device", "category", "type", "severity", "confidence", "lat", "lon", "alert", "acknowledged_at"];
    const lines = list.map((e) => [e.id, parseTs(e.ts).toISOString(), name(e.device_id), e.category, e.type, e.severity, e.confidence ?? "", e.lat ?? "", e.lon ?? "", e.alert, e.acknowledged_at ?? ""].map((v) => `"${String(v).replace(/"/g, '""')}"`).join(","));
    download(`events_${new Date().toISOString().slice(0, 10)}.csv`, [head.join(","), ...lines].join("\n"));
  }
  const toggle = (id: number) => setSelected((s) => { const n = new Set(s); n.has(id) ? n.delete(id) : n.add(id); return n; });
  const openCount = merged.filter((e) => e.alert && !e.acknowledged_at).length;

  return (
    <div className="p-4 lg:p-6">
      <PageHeader title="Alerts & Events" subtitle="Investigate, acknowledge and review detections" icon={<Bell size={20} />}
        actions={<>
          <Button variant="outline" size="sm" onClick={reload}><RefreshCw size={14} className={loading ? "animate-spin" : ""} /> Refresh</Button>
          <Button variant="outline" size="sm" onClick={exportCsv} disabled={!list.length}><Download size={14} /> Export CSV</Button>
        </>} />

      <div className="mb-4 flex flex-wrap items-center gap-3">
        <Tabs value={status} onChange={(v) => { setStatus(v); setSelected(new Set()); }} tabs={[
          { value: "open", label: "Open", count: status === "open" ? list.length : openCount },
          { value: "acked", label: "Acknowledged" }, { value: "alerts", label: "All alerts" }, { value: "all", label: "All events" },
        ]} />
        <div className="relative min-w-48 flex-1">
          <Search size={15} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" />
          <Input aria-label="Search events" className="pl-9" placeholder="Search type, person, details…" value={f.q} onChange={(e) => setF({ ...f, q: e.target.value })} />
        </div>
        <Button variant="outline" size="sm" className="md:hidden" aria-expanded={showFilters} onClick={() => setShowFilters(!showFilters)}><Filter size={14} /> Filters{(f.category || f.severity || f.device || f.since || f.until) ? " •" : ""}</Button>
      </div>
      <Card className={cn("mb-4 flex-wrap items-end gap-3 p-3 md:flex", showFilters ? "flex" : "hidden")}>
        <Filter size={16} className="mb-2.5 hidden text-slate-500 md:block" aria-hidden />
        <Field label="Category" className="w-full sm:w-36"><Select value={f.category} onChange={(e) => setF({ ...f, category: e.target.value })}><option value="">All</option>{CATEGORIES.map((c) => <option key={c} value={c}>{titleCase(c)}</option>)}</Select></Field>
        <Field label="Severity" className="w-full sm:w-32"><Select value={f.severity} onChange={(e) => setF({ ...f, severity: e.target.value })}><option value="">All</option>{SEVERITIES.map((s) => <option key={s} value={s}>{titleCase(s)}</option>)}</Select></Field>
        <Field label="Device" className="w-full sm:w-40"><Select value={f.device} onChange={(e) => setF({ ...f, device: e.target.value })}><option value="">All devices</option>{devices.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</Select></Field>
        <Field label="From" className="w-full sm:w-52"><Input type="datetime-local" value={f.since} onChange={(e) => setF({ ...f, since: e.target.value })} /></Field>
        <Field label="To" className="w-full sm:w-52"><Input type="datetime-local" value={f.until} onChange={(e) => setF({ ...f, until: e.target.value })} /></Field>
        {(f.category || f.severity || f.device || f.since || f.until || f.q) && <Button variant="ghost" size="sm" className="mb-0.5" onClick={() => setF({ category: "", severity: "", device: "", since: "", until: "", q: "" })}>Clear</Button>}
      </Card>

      {canOperate(user) && selected.size > 0 && (
        <div className="sticky top-0 z-10 mb-3 flex items-center gap-3 rounded-xl border border-brand/40 bg-bg-panel/95 px-4 py-2 shadow-glow backdrop-blur">
          <span className="text-sm text-slate-200">{selected.size} selected</span>
          <Button size="sm" variant="primary" onClick={() => ack([...selected])} loading={busy}><CheckCheck size={14} /> Acknowledge</Button>
          <Button size="sm" variant="ghost" onClick={() => setSelected(new Set())}>Clear</Button>
        </div>
      )}

      {error && !rows.length ? <ErrorState message={error} onRetry={reload} /> : list.length === 0 ? (
        <EmptyState icon={<Bell size={22} />} title={status === "open" ? "All clear" : "No matching events"}>
          {status === "open" ? "There are no unacknowledged alerts." : "Try widening the filters or date range."}
        </EmptyState>
      ) : (
        <div className="space-y-5">
          {canOperate(user) && status === "open" && (
            <div className="flex justify-end"><Button size="sm" variant="outline" onClick={() => ack(list.filter((e) => e.alert && !e.acknowledged_at).map((e) => e.id))} loading={busy}><CheckCheck size={14} /> Acknowledge all ({list.length})</Button></div>
          )}
          {groups.map((g) => (
            <div key={g.day}>
              <div className="mb-2 flex items-center gap-3 text-xs font-semibold uppercase tracking-wider text-slate-500">{g.day}<span className="h-px flex-1 bg-line" /><span>{g.items.length}</span></div>
              <Card className="divide-y divide-line/60">
                {g.items.map((e) => {
                  const Icon = CATEGORY_ICON[e.category] ?? Bell;
                  const s = sevStyle(e.severity);
                  return (
                    <div key={e.id} className={cn("flex items-center gap-3 px-3 py-2.5 transition hover:bg-white/[.02]", current?.id === e.id && "bg-brand/5", e.alert && !e.acknowledged_at && "border-l-2 border-l-red-500/70")}>
                      {canOperate(user) && e.alert && !e.acknowledged_at
                        ? <input type="checkbox" aria-label={`Select ${e.type} alert`} checked={selected.has(e.id)} onChange={() => toggle(e.id)} className="h-4 w-4 accent-cyan-400" />
                        : <span className="w-4" />}
                      <span className="hidden w-16 font-mono text-xs text-slate-500 sm:inline">{parseTs(e.ts).toLocaleTimeString([], { hour12: false })}</span>
                      <div className={cn("grid h-8 w-8 shrink-0 place-items-center rounded-lg", s.bg, s.text)}><Icon size={15} /></div>
                      <button onClick={() => openEvent(e.id)} className="min-w-0 flex-1 text-left">
                        <div className="truncate text-sm font-medium text-slate-100">{describe(e)}</div>
                        <div className="truncate text-xs text-slate-500">{name(e.device_id)} · {titleCase(e.category)}{e.track_id != null && ` · track #${e.track_id}`}{e.confidence != null && ` · ${Math.round(e.confidence * 100)}%`}</div>
                      </button>
                      {e.data?.feedback && <Badge tone={e.data.feedback.correct ? "green" : "violet"}>{e.data.feedback.correct ? "confirmed" : "corrected"}</Badge>}
                      {e.recording_id && <Badge tone="brand" className="hidden sm:inline-flex">clip</Badge>}
                      <SeverityBadge severity={e.severity} />
                      <div className="w-16 text-right sm:w-24">
                        {e.acknowledged_at ? <span className="text-xs text-emerald-400/80">✓ acked</span>
                          : e.alert && canOperate(user) ? <Button size="sm" variant="outline" onClick={() => ack([e.id])}><Check size={13} /> Ack</Button>
                          : !e.alert ? <span className="text-xs text-slate-600">event</span> : null}
                      </div>
                    </div>
                  );
                })}
              </Card>
            </div>
          ))}
        </div>
      )}

      <Drawer open={!!current} onClose={() => openEvent(null)}
        title={current && <div className="flex items-center gap-2">{describe(current)} <SeverityBadge severity={current.severity} /></div>}
        actions={current && <>
          <a href={`/incident/${current.id}`} target="_blank" rel="noreferrer"><Button size="sm" variant="outline"><FileText size={14} /> Incident report</Button></a>
          {current.alert && !current.acknowledged_at && canOperate(user) && <Button size="sm" variant="primary" onClick={() => ack([current.id])}><Check size={14} /> Acknowledge</Button>}
        </>}>
        {current && (
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-3 text-sm">
              {[["Time", fmtTs(current.ts)], ["Device", name(current.device_id)], ["Category", titleCase(current.category)], ["Type", titleCase(current.type)],
                ["Track", current.track_id ?? "—"], ["Confidence", current.confidence != null ? `${Math.round(current.confidence * 100)}%` : "—"],
                ["Status", current.acknowledged_at ? `Acknowledged ${fmtTs(current.acknowledged_at)}` : current.alert ? "Open" : "Event (no alert)"], ["Rule", (current as { rule?: string }).rule ?? "built-in"]].map(([k, v]) => (
                <div key={k as string} className="rounded-lg border border-line bg-bg-soft/50 px-3 py-2"><div className="text-[11px] uppercase tracking-wider text-slate-500">{k}</div><div className="mt-0.5 text-slate-200">{v}</div></div>
              ))}
            </div>
            {current.snapshot_path && <img src={authUrl(`/api/events/${current.id}/snapshot`)} className="w-full rounded-lg border border-line" alt="snapshot" onError={(e) => ((e.target as HTMLImageElement).style.display = "none")} />}
            {current.recording_id && (
              <div><div className="mb-1.5 text-xs font-medium uppercase tracking-wider text-slate-500">Event clip</div>
                <video controls className="w-full rounded-lg border border-line bg-black" src={authUrl(`/api/recordings/${current.recording_id}/video`)} /></div>
            )}
            {canOperate(user) && (REVIEWABLE.has(current.category) || current.data?.window_file) && (
              <Feedback ev={current} onDone={(e) => setRows((rs) => (rs ?? []).map((r) => (r.id === e.id ? e : r)))} />
            )}
            {current.lat != null && current.lon != null && (
              <div><div className="mb-1.5 flex items-center gap-1 text-xs font-medium uppercase tracking-wider text-slate-500"><MapPin size={12} /> Location</div>
                <div className="h-48 overflow-hidden rounded-lg border border-line"><MapView devices={[]} online={new Set()} gps={{}} events={[current]} fit={false} /></div></div>
            )}
            <details className="rounded-lg border border-line bg-bg-soft/50">
              <summary className="cursor-pointer px-3 py-2 text-xs font-medium uppercase tracking-wider text-slate-500">Raw data</summary>
              <pre className="overflow-x-auto px-3 pb-3 font-mono text-xs text-slate-300">{JSON.stringify(current.data, null, 2)}</pre>
            </details>
          </div>
        )}
      </Drawer>
    </div>
  );
}
