import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Cctv, Clock3, Film, FingerprintPattern, Inbox, Keyboard, Map as MapIcon, ShieldCheck, Siren, Timer, UserCheck, UserSquare2, X as XIcon } from "lucide-react";
import { AssignMenu, CaseStatusBadge, CaseStepper, CaseTimeline, EscalateMenu, ResolveMenu, useDirectory } from "@/components/CaseActions";
import { bulk } from "@/lib/cases";
import { caseOf, fmtDuration, isCamera, timeAgo } from "@/lib/api";
import { Avatar, CountUp, Kbd, Menu, MenuItem, MenuLabel } from "@/components/ui";
import { Bell, Check, CheckCheck, Download, FileText, Filter, MapPin, RefreshCw, Search, ThumbsDown, ThumbsUp } from "lucide-react";
import { toast } from "sonner";
import { ApiError, authUrl, DISPOSITIONS, EventRow, fmtTs, LabelSet, parseTs, post } from "@/lib/api";
import { canOperate, useAuth } from "@/lib/auth";
import { useApi, useSecond } from "@/lib/hooks";
import { useLive, useLiveStore } from "@/lib/live";
import { cn, DEFAULT_LABELS, download, SEVERITIES, sevStyle, titleCase } from "@/lib/utils";
import { Badge, Button, Card, Drawer, EmptyState, ErrorState, Field, Input, PageHeader, Select, SeverityBadge, Tabs } from "@/components/ui";
import EventItem, { CATEGORY_ICON, describe } from "@/components/EventItem";
import MapView from "@/components/MapView";

const PAGE = 60; // alert rows rendered per step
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

type Queue = "new" | "progress" | "mine" | "resolved" | "alerts" | "all";
const QUEUE_STATUS: Partial<Record<Queue, string>> = { new: "new", progress: "acknowledged,investigating", mine: "new,acknowledged,investigating", resolved: "resolved" };
const LEGACY: Record<string, Queue> = { open: "new", acked: "progress" };
/** Unacknowledged alerts older than this are shown as breaching the response target. */
const SLA_SECONDS = 300;

function Age({ ts }: { ts: string }) {
  const now = useSecond();
  const sec = Math.max(0, (now - parseTs(ts).getTime()) / 1000);
  const late = sec > SLA_SECONDS;
  return (
    <span title={`Waiting ${fmtDuration(sec)} · target ${SLA_SECONDS / 60} min`} className={cn("inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 font-mono text-[11px]", late ? "bg-red-500/15 text-red-300" : "bg-slate-800 text-slate-300")}>
      <Timer size={11} className={late ? "animate-pulse" : ""} />{fmtDuration(sec)}
    </span>
  );
}

function QueueTile({ label, value, display, icon, tone, active, onClick, sub }: { label: string; value: number | null | undefined; display?: React.ReactNode; icon: React.ReactNode; tone: string; active?: boolean; onClick?: () => void; sub?: React.ReactNode }) {
  return (
    <button onClick={onClick} className={cn("group relative overflow-hidden rounded-xl border bg-bg-panel/70 p-3 text-left transition hover:-translate-y-0.5 hover:border-line-strong", active ? "border-brand/50 shadow-glow" : "border-line")}>
      <div className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-wider text-slate-400"><span className={cn("grid h-6 w-6 place-items-center rounded-md", tone)}>{icon}</span>{label}</div>
      <div className="mt-2 font-mono text-2xl font-semibold text-white">{display ?? (value == null ? "—" : <CountUp value={value} />)}</div>
      {sub && <div className="mt-0.5 truncate text-[11px] text-slate-500">{sub}</div>}
    </button>
  );
}

interface RowActions { hover: (idx: number) => void; open: (id: number) => void; toggle: (id: number) => void; ack: (ids: number[]) => void }
/** One alert line. Memoised: moving the keyboard cursor or a new live alert re-renders only the rows that changed. */
const AlertRow = memo(function AlertRow({ e, deviceName, isCursor, isOpen, checked, operate, animate, assignee, actions, idx }: {
  e: EventRow; deviceName: string; isCursor: boolean; isOpen: boolean; checked: boolean; operate: boolean; animate: boolean; assignee?: string; actions: RowActions; idx: number;
}) {
  const Icon = CATEGORY_ICON[e.category] ?? Bell;
  const s = sevStyle(e.severity);
  const st = caseOf(e);
  return (
    <div data-row={e.id} onMouseEnter={() => actions.hover(idx)}
      className={cn("relative flex items-center gap-2 px-3 py-2.5 sm:gap-3 transition-colors hover:bg-white/[.025]", isOpen && "bg-brand/5", isCursor && "bg-white/[.03]", animate && "animate-row-in")}>
      <span className="absolute inset-y-1 left-0 w-[3px] rounded-r" style={{ background: e.alert && st !== "resolved" ? s.hex : "transparent" }} />
      {operate && e.alert
        ? <input type="checkbox" aria-label={`Select ${e.type} alert`} checked={checked} onChange={() => actions.toggle(e.id)} className="h-4 w-4 accent-cyan-400" />
        : <span className="w-4" />}
      <span className="hidden w-16 font-mono text-xs text-slate-500 sm:inline">{parseTs(e.ts).toLocaleTimeString([], { hour12: false })}</span>
      <div className={cn("hidden h-9 w-9 shrink-0 place-items-center rounded-lg sm:grid", s.bg, s.text, e.severity === "critical" && st === "new" && "animate-pulse")}><Icon size={16} /></div>
      <button onClick={() => actions.open(e.id)} className="min-w-0 flex-1 text-left">
        <div className="flex items-center gap-2">
          <span className="truncate text-sm font-medium text-slate-100">{describe(e)}</span>
          {e.recording_id && <Film size={12} className="shrink-0 text-brand" aria-label="has clip" />}
          {e.data?.feedback && <Badge tone={e.data.feedback.correct ? "green" : "violet"}>{e.data.feedback.correct ? "confirmed" : "corrected"}</Badge>}
        </div>
        <div className="truncate text-xs text-slate-500">{deviceName} · {titleCase(e.category)}{e.track_id != null && ` · track #${e.track_id}`}{e.confidence != null && ` · ${Math.round(e.confidence * 100)}%`}</div>
      </button>
      {e.alert && <span className="hidden lg:inline-flex"><CaseStatusBadge ev={e} /></span>}
      {e.alert && st === "new" && <span className="hidden md:inline-flex"><Age ts={e.ts} /></span>}
      <SeverityBadge severity={e.severity} />
      {e.alert && <span className="hidden sm:inline-flex">{operate ? <AssignMenu ev={e} compact /> : <Avatar name={assignee} size={26} />}</span>}
      <div className="flex shrink-0 items-center justify-end gap-0.5 sm:w-[104px]">
        {!e.alert ? <span className="text-xs text-slate-600">event</span>
          : !operate ? null
          : st === "new" ? <Button size="sm" variant="outline" onClick={() => actions.ack([e.id])}><Check size={13} /> Ack</Button>
          : st !== "resolved" ? <><EscalateMenu ev={e} size="icon" /><ResolveMenu ev={e} size="icon" /></>
          : <span className="text-xs text-emerald-400/80">✓ closed</span>}
      </div>
    </div>
  );
});

export default function AlertsPage() {
  const { user } = useAuth();
  const store = useLiveStore();
  const devices = useLive((s) => s.devices);
  const liveEvents = useLive((s) => s.events);
  const updates = useLive((s) => s.updates);
  const counts = useLive((s) => s.counts);
  const people = useDirectory();
  const [params, setParams] = useSearchParams();
  const initial = params.get("status");
  const [queue, setQueue] = useState<Queue>((initial && (LEGACY[initial] ?? initial)) as Queue || "new");
  const [f, setF] = useState({ category: "", severity: "", device: params.get("device") ?? "", since: "", until: "", q: "" });
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [cursor, setCursor] = useState(0);
  const [showFilters, setShowFilters] = useState(false);
  const [busy, setBusy] = useState(false);
  const operate = canOperate(user);

  const query = useMemo(() => {
    const q = new URLSearchParams({ limit: "500" });
    if (queue !== "all") q.set("alert", "true");
    if (QUEUE_STATUS[queue]) q.set("case_status", QUEUE_STATUS[queue]!);
    if (queue === "mine" && user) q.set("assigned_to", String(user.id));
    if (f.category) q.set("category", f.category);
    if (f.device) q.set("device_id", f.device);
    if (f.since) q.set("since", new Date(f.since).toISOString());
    if (f.until) q.set("until", new Date(f.until).toISOString());
    return q.toString();
  }, [queue, user, f.category, f.device, f.since, f.until]);
  const { data: rows = [], setData: setRows, loading, error, reload } = useApi<EventRow[]>(`/api/events?${query}`);
  // keep the list fresh when other operators act on alerts we're not showing yet
  const knownIds = useRef(new Set<number>());

  /** Does this alert belong in the selected queue (after someone changed it)? */
  const inQueue = useCallback((e: EventRow) => {
    const st = caseOf(e);
    if (queue !== "all" && !e.alert) return false;
    if (queue === "new") return st === "new";
    if (queue === "progress") return st === "acknowledged" || st === "investigating";
    if (queue === "mine") return st !== "resolved" && e.assigned_to === user?.id;
    if (queue === "resolved") return st === "resolved";
    return true;
  }, [queue, user]);

  // Server rows + live arrivals, with operators' changes (assign / escalate / resolve) applied on top.
  const merged = useMemo(() => {
    const ids = new Set(rows.map((r) => r.id));
    const live = liveEvents.filter((e) => !ids.has(e.id) && (!f.category || e.category === f.category) && (!f.device || String(e.device_id) === f.device));
    const ackMap = new Map(liveEvents.filter((e) => e.acknowledged_at).map((e) => [e.id, e]));
    return [...live, ...rows].map((r) => {
      const u = updates[r.id];
      const l = ackMap.get(r.id);
      const base = l && !r.acknowledged_at ? { ...r, acknowledged_at: l.acknowledged_at, case_status: l.case_status ?? r.case_status } : r;
      return u ? { ...base, ...u } : base;
    });
  }, [rows, liveEvents, updates, f.category, f.device]);
  const list = useMemo(() => merged.filter((e) => inQueue(e)
    && (!f.severity || e.severity === f.severity)
    && (!f.q || `${e.type} ${e.category} ${e.data?.name ?? ""} ${JSON.stringify(e.data)}`.toLowerCase().includes(f.q.toLowerCase())))
    .sort((a, b) => parseTs(b.ts).getTime() - parseTs(a.ts).getTime()), [merged, inQueue, f.severity, f.q]);
  useEffect(() => { list.forEach((e) => knownIds.current.add(e.id)); }, [list]);
  const firstPaint = useRef(true);
  useEffect(() => { if (!loading) setTimeout(() => (firstPaint.current = false), 50); }, [loading]);

  // Render the list in pages: a few hundred rows of menus and badges made the tab sluggish.
  const [limit, setLimit] = useState(PAGE);
  useEffect(() => setLimit(PAGE), [queue, f]);
  useEffect(() => { if (cursor >= limit - 5) setLimit((l) => l + PAGE); }, [cursor, limit]);
  const more = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = more.current;
    if (!el) return;
    const io = new IntersectionObserver(([x]) => x.isIntersecting && setLimit((l) => l + PAGE), { rootMargin: "400px" });
    io.observe(el);
    return () => io.disconnect();
  });
  const indexOf = useMemo(() => new Map(list.map((e, i) => [e.id, i])), [list]);
  const groups = useMemo(() => {
    const g: { day: string; items: EventRow[]; total: number }[] = [];
    list.forEach((e, i) => {
      const day = parseTs(e.ts).toLocaleDateString([], { weekday: "long", day: "numeric", month: "long" });
      if (g.at(-1)?.day !== day) g.push({ day, items: [], total: 0 });
      const cur = g.at(-1)!;
      cur.total++;
      if (i < limit) cur.items.push(e);
    });
    return g.filter((x) => x.items.length);
  }, [list, limit]);

  const openId = Number(params.get("event")) || null;
  const current = openId ? merged.find((e) => e.id === openId) ?? (updates[openId] as EventRow | undefined) ?? liveEvents.find((e) => e.id === openId) ?? null : null;
  const { data: fetched } = useApi<EventRow[]>(openId && !current ? `/api/events?limit=1000&since=${encodeURIComponent(new Date(Date.now() - 30 * 86400e3).toISOString())}` : null, [openId]);
  const shown = current ?? fetched?.find((e) => e.id === openId) ?? null;
  useEffect(() => { store.markAlertsSeen(); }, [store]);
  const name = (id: number | null) => devices.find((d) => d.id === id)?.name ?? (id ? `Device ${id}` : "System");
  const openEvent = (id: number | null) => { const p = new URLSearchParams(params); if (id) p.set("event", String(id)); else p.delete("event"); setParams(p, { replace: true }); };
  const switchQueue = (q: Queue) => { setQueue(q); setSelected(new Set()); setCursor(0); const p = new URLSearchParams(params); p.set("status", q); setParams(p, { replace: true }); };

  async function ack(ids: number[]) {
    if (!ids.length) return;
    setBusy(true);
    const out = await bulk(store, ids, "ack");
    setBusy(false);
    if (out) { out.forEach((e) => store.ackLocal(e.id)); setRows((rs) => (rs ?? []).map((r) => out.find((o) => o.id === r.id) ?? r)); }
    setSelected(new Set());
  }
  async function bulkDo(action: "assign" | "resolve", extra: Parameters<typeof bulk>[3]) {
    setBusy(true);
    await bulk(store, [...selected], action, extra);
    setBusy(false);
    setSelected(new Set());
  }
  function exportCsv(only?: EventRow[]) {
    const src = only ?? list;
    const head = ["id", "time", "device", "category", "type", "severity", "confidence", "status", "assignee", "disposition", "lat", "lon", "acknowledged_at", "resolved_at"];
    const lines = src.map((e) => [e.id, parseTs(e.ts).toISOString(), name(e.device_id), e.category, e.type, e.severity, e.confidence ?? "", caseOf(e), people.find((p) => p.id === e.assigned_to)?.username ?? "", e.disposition ?? "", e.lat ?? "", e.lon ?? "", e.acknowledged_at ?? "", e.resolved_at ?? ""].map((v) => `"${String(v).replace(/"/g, '""')}"`).join(","));
    download(`alerts_${queue}_${new Date().toISOString().slice(0, 10)}.csv`, [head.join(","), ...lines].join("\n"));
    toast.success(`Exported ${src.length} row${src.length === 1 ? "" : "s"}`);
  }
  const toggle = (id: number) => setSelected((s) => { const n = new Set(s); n.has(id) ? n.delete(id) : n.add(id); return n; });
  // Stable callbacks for the memoised rows (they read the latest handlers through a ref).
  const handlers = useRef({ open: openEvent, ack, toggle });
  handlers.current = { open: openEvent, ack, toggle };
  const rowActions = useMemo<RowActions>(() => ({
    hover: (i) => setCursor(i), open: (id) => handlers.current.open(id), toggle: (id) => handlers.current.toggle(id), ack: (ids) => handlers.current.ack(ids),
  }), []);

  // Keyboard triage: J/K move, Enter opens, A acknowledges, X selects, M assigns to me.
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest("input, textarea, select, [role=dialog]") || e.ctrlKey || e.metaKey || e.altKey) return;
      const cur = list[cursor];
      if (e.key === "j") setCursor((c) => Math.min(list.length - 1, c + 1));
      else if (e.key === "k") setCursor((c) => Math.max(0, c - 1));
      else if (e.key === "Enter" && cur) openEvent(cur.id);
      else if (e.key === "a" && cur && operate && cur.alert && !cur.acknowledged_at) ack([cur.id]);
      else if (e.key === "x" && cur) toggle(cur.id);
      else if (e.key === "m" && cur && operate && user) bulk(store, [cur.id], "assign", { user_id: user.id });
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { document.querySelector(`[data-row="${list[cursor]?.id}"]`)?.scrollIntoView({ block: "nearest" }); }, [cursor]); // eslint-disable-line react-hooks/exhaustive-deps

  const filtersOn = !!(f.category || f.severity || f.device || f.since || f.until);
  const unackedInList = list.filter((e) => e.alert && !e.acknowledged_at);
  const camera = shown && devices.find((d) => d.id === shown.device_id && isCamera(d));
  const gid = shown?.data?.global_id as string | undefined;

  return (
    <div className="p-4 lg:p-6">
      <PageHeader title="Alert Queue" subtitle="Triage, assign, escalate and close alerts as a team" icon={<Bell size={20} />}
        actions={<>
          <Menu className="hidden md:inline-block" trigger={() => <Button variant="ghost" size="sm" aria-label="Keyboard shortcuts"><Keyboard size={14} /> Shortcuts</Button>}>
            {() => <div className="space-y-1.5 p-3 text-xs text-slate-300">
              {[["J / K", "Next / previous alert"], ["Enter", "Open details"], ["A", "Acknowledge"], ["M", "Assign to me"], ["X", "Select for bulk action"], ["Esc", "Close details"]].map(([k, v]) => <div key={k} className="flex items-center justify-between gap-6"><span>{v}</span><Kbd>{k}</Kbd></div>)}
            </div>}
          </Menu>
          <Button variant="outline" size="sm" onClick={() => { reload(); store.refreshCounts(0); }}><RefreshCw size={14} className={loading ? "animate-spin" : ""} /> Refresh</Button>
          <Button variant="outline" size="sm" onClick={() => exportCsv()} disabled={!list.length}><Download size={14} /> Export CSV</Button>
        </>} />

      <div className="-mx-4 mb-4 flex snap-x gap-3 overflow-x-auto px-4 pb-1 md:mx-0 md:grid md:grid-cols-3 md:overflow-visible md:px-0 md:pb-0 xl:grid-cols-5 [&>*]:min-w-[168px] [&>*]:snap-start">
        <QueueTile label="Needs action" value={counts?.unacknowledged} icon={<Siren size={13} />} tone="bg-red-500/15 text-red-300" active={queue === "new"} onClick={() => switchQueue("new")}
          sub={counts?.oldest_unacknowledged ? <>oldest waiting {timeAgo(counts.oldest_unacknowledged).replace(" ago", "")}</> : "queue is clear"} />
        <QueueTile label="In progress" value={counts ? counts.active - counts.unacknowledged : null} icon={<Clock3 size={13} />} tone="bg-violet-500/15 text-violet-300" active={queue === "progress"} onClick={() => switchQueue("progress")} sub={`${counts?.investigating ?? 0} under investigation`} />
        <QueueTile label="Assigned to me" value={counts?.mine} icon={<UserCheck size={13} />} tone="bg-sky-500/15 text-sky-300" active={queue === "mine"} onClick={() => switchQueue("mine")} sub={`${counts?.unassigned ?? 0} unassigned in total`} />
        <QueueTile label="Resolved · 24 h" value={counts?.resolved_24h} icon={<ShieldCheck size={13} />} tone="bg-emerald-500/15 text-emerald-300" active={queue === "resolved"} onClick={() => switchQueue("resolved")} sub={`of ${counts?.alerts_24h ?? 0} alerts raised`} />
        <QueueTile label="Avg. response · 24 h" value={null} display={fmtDuration(counts?.mtta_24h_seconds)} onClick={() => switchQueue("alerts")} icon={<Timer size={13} />} tone="bg-amber-500/15 text-amber-300"
          sub={counts?.mtta_24h_seconds != null ? (counts.mtta_24h_seconds <= SLA_SECONDS ? "within the 5 min target" : "slower than the 5 min target") : "no acknowledged alerts yet"} />
      </div>

      <div className="mb-4 flex flex-wrap items-center gap-3">
        <Tabs value={queue} onChange={switchQueue} tabs={[
          { value: "new", label: "Needs action", count: counts?.unacknowledged }, { value: "progress", label: "In progress" },
          { value: "mine", label: "Mine", count: counts?.mine || undefined }, { value: "resolved", label: "Resolved" },
          { value: "alerts", label: "All alerts" }, { value: "all", label: "All events" },
        ]} />
        <div className="relative min-w-48 flex-1">
          <Search size={15} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" />
          <Input aria-label="Search events" className="pl-9" placeholder="Search type, person, details…" value={f.q} onChange={(e) => setF({ ...f, q: e.target.value })} />
        </div>
        <Button variant={filtersOn ? "primary" : "outline"} size="sm" aria-expanded={showFilters} onClick={() => setShowFilters(!showFilters)}><Filter size={14} /> Filters{filtersOn ? " •" : ""}</Button>
      </div>
      {showFilters && (
        <Card className="mb-4 flex flex-wrap items-end gap-3 p-3 animate-fade-in">
          <Field label="Category" className="w-full sm:w-36"><Select value={f.category} onChange={(e) => setF({ ...f, category: e.target.value })}><option value="">All</option>{CATEGORIES.map((c) => <option key={c} value={c}>{titleCase(c)}</option>)}</Select></Field>
          <Field label="Severity" className="w-full sm:w-32"><Select value={f.severity} onChange={(e) => setF({ ...f, severity: e.target.value })}><option value="">All</option>{SEVERITIES.map((s) => <option key={s} value={s}>{titleCase(s)}</option>)}</Select></Field>
          <Field label="Device" className="w-full sm:w-40"><Select value={f.device} onChange={(e) => setF({ ...f, device: e.target.value })}><option value="">All devices</option>{devices.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</Select></Field>
          <Field label="From" className="w-full sm:w-52"><Input type="datetime-local" value={f.since} onChange={(e) => setF({ ...f, since: e.target.value })} /></Field>
          <Field label="To" className="w-full sm:w-52"><Input type="datetime-local" value={f.until} onChange={(e) => setF({ ...f, until: e.target.value })} /></Field>
          {(filtersOn || f.q) && <Button variant="ghost" size="sm" className="mb-0.5" onClick={() => setF({ category: "", severity: "", device: "", since: "", until: "", q: "" })}>Clear</Button>}
        </Card>
      )}

      {operate && selected.size > 0 && (
        <div className="sticky top-0 z-20 mb-3 flex flex-wrap items-center gap-2 rounded-xl border border-brand/40 bg-bg-panel/95 px-4 py-2 shadow-glow backdrop-blur animate-pop-in">
          <span className="mr-1 text-sm font-medium text-slate-100">{selected.size} selected</span>
          <Button size="sm" variant="primary" onClick={() => ack([...selected])} loading={busy}><CheckCheck size={14} /> Acknowledge</Button>
          {user && <Button size="sm" variant="outline" onClick={() => bulkDo("assign", { user_id: user.id })}><UserCheck size={14} /> Assign to me</Button>}
          <Menu align="left" trigger={() => <Button size="sm" variant="outline"><UserSquare2 size={14} /> Assign to…</Button>}>
            {(close) => <>{people.map((p) => <MenuItem key={p.id} icon={<Avatar name={p.username} size={18} />} onClick={() => { close(); bulkDo("assign", { user_id: p.id }); }}>{p.username}</MenuItem>)}</>}
          </Menu>
          <Menu align="left" trigger={() => <Button size="sm" variant="success"><ShieldCheck size={14} /> Resolve…</Button>}>
            {(close) => <><MenuLabel>Close selected as</MenuLabel>{DISPOSITIONS.map((d) => <MenuItem key={d.value} hint={d.hint} onClick={() => { close(); bulkDo("resolve", { disposition: d.value }); }}>{d.label}</MenuItem>)}</>}
          </Menu>
          <Button size="sm" variant="ghost" onClick={() => exportCsv(list.filter((e) => selected.has(e.id)))}><Download size={14} /> Export</Button>
          <Button size="sm" variant="ghost" className="ml-auto" onClick={() => setSelected(new Set())}><XIcon size={14} /> Clear</Button>
        </div>
      )}

      {error && !rows.length ? <ErrorState message={error} onRetry={reload} /> : loading && !rows.length ? (
        <div className="space-y-2">{Array.from({ length: 6 }, (_, i) => <div key={i} className="h-14 animate-pulse rounded-xl bg-slate-800/40" style={{ animationDelay: `${i * 80}ms` }} />)}</div>
      ) : list.length === 0 ? (
        <EmptyState icon={queue === "new" ? <ShieldCheck size={22} className="text-emerald-400" /> : <Inbox size={22} />} title={queue === "new" ? "All clear" : queue === "mine" ? "Nothing assigned to you" : "No matching alerts"}>
          {queue === "new" ? "Every alert has been acknowledged. New detections appear here instantly." : queue === "mine" ? "Use Assign to me on an alert to take ownership of it." : "Try another queue or widen the filters."}
        </EmptyState>
      ) : (
        <div className="space-y-5">
          {operate && unackedInList.length > 1 && (
            <div className="flex items-center justify-between gap-3">
              <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-400">
                <input type="checkbox" className="h-4 w-4 accent-cyan-400" checked={selected.size > 0 && list.every((e) => selected.has(e.id))}
                  onChange={(e) => setSelected(e.target.checked ? new Set(list.map((x) => x.id)) : new Set())} /> Select all {list.length}
              </label>
              <Button size="sm" variant="outline" onClick={() => ack(unackedInList.map((e) => e.id))} loading={busy}><CheckCheck size={14} /> Acknowledge all ({unackedInList.length})</Button>
            </div>
          )}
          {groups.map((g) => (
            <div key={g.day}>
              <div className="mb-2 flex items-center gap-3 text-xs font-semibold uppercase tracking-wider text-slate-500">{g.day}<span className="h-px flex-1 bg-line" /><span>{g.total}</span></div>
              <Card className="divide-y divide-line/60 overflow-visible">
                {g.items.map((e) => {
                  const idx = indexOf.get(e.id) ?? 0;
                  return <AlertRow key={e.id} e={e} deviceName={name(e.device_id)} isCursor={cursor === idx} isOpen={shown?.id === e.id}
                    checked={selected.has(e.id)} operate={operate} animate={!firstPaint.current}
                    assignee={e.assigned_to ? people.find((p) => p.id === e.assigned_to)?.username : undefined} actions={rowActions} idx={idx} />;
                })}
              </Card>
            </div>
          ))}
          {list.length > limit && (
            <div ref={more} className="flex justify-center">
              <Button size="sm" variant="ghost" onClick={() => setLimit((l) => l + PAGE)}>Show more ({list.length - limit} older)</Button>
            </div>
          )}
        </div>
      )}

      <Drawer open={!!shown} onClose={() => openEvent(null)}
        title={shown && <div className="flex flex-wrap items-center gap-2">{describe(shown)} <SeverityBadge severity={shown.severity} />{shown.alert && <CaseStatusBadge ev={shown} />}</div>}
        actions={shown && <a href={`/incident/${shown.id}`} target="_blank" rel="noreferrer"><Button size="sm" variant="ghost" title="Printable incident report"><FileText size={14} /> Report</Button></a>}>
        {shown && (
          <div className="space-y-5">
            {shown.alert && (
              <Card className="space-y-4 p-4">
                <CaseStepper ev={shown} />
                {operate && (
                  <div className="flex flex-wrap items-center gap-2 border-t border-line pt-3">
                    {!shown.acknowledged_at && <Button size="sm" variant="primary" onClick={() => ack([shown.id])}><Check size={14} /> Acknowledge</Button>}
                    <AssignMenu ev={shown} />
                    {caseOf(shown) !== "resolved" && <EscalateMenu ev={shown} />}
                    <ResolveMenu ev={shown} />
                  </div>
                )}
                {caseOf(shown) === "new" && <div className="flex items-center gap-2 text-xs text-slate-400"><Age ts={shown.ts} /> waiting for an operator</div>}
              </Card>
            )}

            <div className="flex flex-wrap gap-2">
              {camera && <Link to={`/live?device=${camera.id}`}><Button size="sm" variant="outline"><Cctv size={14} /> Watch {camera.name} live</Button></Link>}
              {shown.lat != null && shown.lon != null && <Link to={`/map?lat=${shown.lat}&lon=${shown.lon}`}><Button size="sm" variant="outline"><MapIcon size={14} /> Show on map</Button></Link>}
              {shown.recording_id && <Link to={`/recordings?play=${shown.recording_id}`}><Button size="sm" variant="outline"><Film size={14} /> Open clip</Button></Link>}
              {gid && <Link to={`/identities?id=${String(gid).replace(/\D/g, "")}`}><Button size="sm" variant="outline"><FingerprintPattern size={14} /> Identity {gid}</Button></Link>}
              {shown.person_id && <Link to={`/people?person=${shown.person_id}`}><Button size="sm" variant="outline"><UserSquare2 size={14} /> Person profile</Button></Link>}
            </div>

            {shown.snapshot_path && shown.snapshot_path !== "live" && <img src={authUrl(`/api/events/${shown.id}/snapshot`)} className="w-full rounded-lg border border-line" alt="snapshot" onError={(e) => ((e.target as HTMLImageElement).style.display = "none")} />}
            {shown.recording_id && (
              <div><div className="mb-1.5 text-xs font-medium uppercase tracking-wider text-slate-500">Event clip</div>
                <video controls className="w-full rounded-lg border border-line bg-black" src={authUrl(`/api/recordings/${shown.recording_id}/video`)} /></div>
            )}

            <div className="grid grid-cols-2 gap-3 text-sm">
              {[["Time", fmtTs(shown.ts)], ["Device", name(shown.device_id)], ["Category", titleCase(shown.category)], ["Type", titleCase(shown.type)],
                ["Track", shown.track_id ?? "—"], ["Confidence", shown.confidence != null ? `${Math.round(shown.confidence * 100)}%` : "—"],
                ["Assignee", people.find((p) => p.id === shown.assigned_to)?.username ?? "Unassigned"], ["Rule", (shown as { rule?: string }).rule ?? "built-in"]].map(([k, v]) => (
                <div key={k as string} className="rounded-lg border border-line bg-bg-soft/50 px-3 py-2"><div className="text-[11px] uppercase tracking-wider text-slate-500">{k}</div><div className="mt-0.5 truncate text-slate-200">{v}</div></div>
              ))}
            </div>

            {operate && (REVIEWABLE.has(shown.category) || shown.data?.window_file) && (
              <Feedback ev={shown} onDone={(e) => setRows((rs) => (rs ?? []).map((r) => (r.id === e.id ? e : r)))} />
            )}

            {shown.lat != null && shown.lon != null && (
              <div><div className="mb-1.5 flex items-center gap-1 text-xs font-medium uppercase tracking-wider text-slate-500"><MapPin size={12} /> Location</div>
                <div className="h-48 overflow-hidden rounded-lg border border-line"><MapView devices={[]} online={new Set()} gps={{}} events={[shown]} fit={false} /></div></div>
            )}

            {shown.alert && (
              <div><div className="mb-3 text-xs font-medium uppercase tracking-wider text-slate-500">Case timeline</div>
                <CaseTimeline ev={shown} canEdit={operate} /></div>
            )}

            <details className="rounded-lg border border-line bg-bg-soft/50">
              <summary className="cursor-pointer px-3 py-2 text-xs font-medium uppercase tracking-wider text-slate-500">Raw data</summary>
              <pre className="overflow-x-auto px-3 pb-3 font-mono text-xs text-slate-300">{JSON.stringify(shown.data, null, 2)}</pre>
            </details>
          </div>
        )}
      </Drawer>
    </div>
  );
}
