import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { ChevronLeft, ChevronRight, Clock, Download, Film, Filter, Play, Trash2 } from "lucide-react";
import { toast } from "sonner";
import { api, authUrl, del, EventRow, fmtTs, parseTs, Recording, timeAgo } from "@/lib/api";
import { isAdmin, useAuth } from "@/lib/auth";
import { useApi } from "@/lib/hooks";
import { go, useLive } from "@/lib/live";
import { cn, deviceColor, titleCase } from "@/lib/utils";
import { Badge, Button, ErrorState, Card, EmptyState, Field, Input, Modal, PageHeader, Select, Tabs } from "@/components/ui";
import EventItem from "@/components/EventItem";

const dur = (r: Recording) => (r.ended_at ? Math.max(0, Math.round((parseTs(r.ended_at).getTime() - parseTs(r.started_at).getTime()) / 1000)) : null);
const fmtDur = (s: number | null) => (s == null ? "live" : s >= 60 ? `${Math.floor(s / 60)}m ${s % 60}s` : `${s}s`);

const PAGE = 30;

// A still JPEG poster, loaded only when it scrolls into view. Never a <video> here: a page of video
// previews makes the browser open and decode every clip at once and the whole tab freezes.
function Thumb({ r }: { r: Recording }) {
  const [err, setErr] = useState(false);
  if (!r.ended_at || err) return <div className="grid h-full w-full place-items-center bg-gradient-to-br from-slate-900 to-black text-slate-600"><Film size={28} /></div>;
  return <img loading="lazy" decoding="async" alt="" src={authUrl(`/api/recordings/${r.id}/thumb`)} onError={() => setErr(true)} className="h-full w-full object-cover" />;
}

export default function RecordingsPage() {
  const { user } = useAuth();
  const devices = useLive((s) => s.devices);
  const [f, setF] = useState({ device: "", trigger: "", since: "", until: "" });
  const [view, setView] = useState<"grid" | "list">("grid");
  const [playing, setPlaying] = useState<Recording | null>(null);
  const [page, setPage] = useState(0);
  useEffect(() => setPage(0), [f]);
  const filters = useMemo(() => {
    const p = new URLSearchParams();
    if (f.device) p.set("device_id", f.device);
    if (f.trigger) p.set("trigger", f.trigger);
    if (f.since) p.set("since", new Date(f.since).toISOString());
    if (f.until) p.set("until", new Date(f.until).toISOString());
    return p.toString();
  }, [f]);
  const { data: rows = [], reload, loading, error } = useApi<Recording[]>(`/api/recordings?${filters}&limit=${PAGE}&offset=${page * PAGE}`);
  const { data: total } = useApi<{ count: number; seconds: number }>(`/api/recordings/count?${filters}`);
  const pages = Math.max(1, Math.ceil((total?.count ?? 0) / PAGE));
  const { data: linked = [] } = useApi<EventRow[]>(playing ? `/api/events?device_id=${playing.device_id}&since=${encodeURIComponent(new Date(parseTs(playing.started_at).getTime() - 15000).toISOString())}${playing.ended_at ? `&until=${encodeURIComponent(new Date(parseTs(playing.ended_at).getTime() + 5000).toISOString())}` : ""}&limit=50` : null, [playing?.id]);
  const name = (id: number) => devices.find((d) => d.id === id)?.name ?? `Device ${id}`;
  const [params, setParams] = useSearchParams(); // ?play=<id> from an alert's "Open clip"
  useEffect(() => {
    const want = Number(params.get("play"));
    if (!want) return;
    params.delete("play"); setParams(params, { replace: true });
    api<Recording>(`/api/recordings/${want}`).then(setPlaying).catch(() => toast("That clip is no longer available"));
  }, [params]); // eslint-disable-line react-hooks/exhaustive-deps

  async function remove(r: Recording) {
    if (!confirm(`Delete recording #${r.id}? This removes the video file.`)) return;
    await del(`/api/recordings/${r.id}`); toast("Recording deleted"); setPlaying(null); reload();
  }

  return (
    <div className="p-4 lg:p-6">
      <PageHeader title="Recordings" subtitle={`${total?.count ?? rows.length} clips · ${fmtDur(total?.seconds ?? 0)} of footage`} icon={<Film size={20} />}
        actions={<Tabs value={view} onChange={setView} tabs={[{ value: "grid", label: "Grid" }, { value: "list", label: "List" }]} />} />
      <Card className="mb-5 flex flex-wrap items-end gap-3 p-3">
        <Filter size={16} className="mb-2.5 text-slate-500" />
        <Field label="Device" className="w-44"><Select value={f.device} onChange={(e) => setF({ ...f, device: e.target.value })}><option value="">All devices</option>{devices.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</Select></Field>
        <Field label="Trigger" className="w-40"><Select value={f.trigger} onChange={(e) => setF({ ...f, trigger: e.target.value })}><option value="">All</option><option value="event">Event clips</option><option value="manual">Manual</option></Select></Field>
        <Field label="From" className="w-52"><Input type="datetime-local" value={f.since} onChange={(e) => setF({ ...f, since: e.target.value })} /></Field>
        <Field label="To" className="w-52"><Input type="datetime-local" value={f.until} onChange={(e) => setF({ ...f, until: e.target.value })} /></Field>
      </Card>

      {error ? <ErrorState message={error} onRetry={reload} /> : !loading && rows.length === 0 ? (
        <EmptyState icon={<Film size={22} />} title="No recordings found">Clips are recorded automatically when an alert rule fires, or manually from the Live Wall.</EmptyState>
      ) : view === "grid" ? (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4">
          {rows.map((r) => (
            <button key={r.id} onClick={() => setPlaying(r)} className="group overflow-hidden rounded-xl border border-line bg-bg-panel/70 text-left transition hover:border-brand/40 hover:shadow-glow">
              <div className="relative aspect-video bg-black">
                <Thumb r={r} />
                <div className="absolute inset-0 grid place-items-center bg-black/30 opacity-0 transition group-hover:opacity-100"><div className="grid h-12 w-12 place-items-center rounded-full bg-brand text-slate-950"><Play size={20} fill="currentColor" /></div></div>
                <span className="absolute bottom-2 right-2 rounded bg-black/70 px-1.5 font-mono text-[11px] text-white">{fmtDur(dur(r))}</span>
                <span className="absolute left-2 top-2"><Badge tone={r.trigger === "event" ? "red" : "brand"}>{titleCase(r.trigger)}</Badge></span>
              </div>
              <div className="p-3">
                <div className="flex items-center gap-2"><span className="h-2 w-2 rounded-full" style={{ background: deviceColor(r.device_id) }} /><span className="truncate text-sm font-medium text-slate-100">{name(r.device_id)}</span></div>
                <div className="mt-1 flex items-center gap-1 text-xs text-slate-500"><Clock size={11} /> {fmtTs(r.started_at)} · {timeAgo(r.started_at)}</div>
              </div>
            </button>
          ))}
        </div>
      ) : (
        <Card className="divide-y divide-line/60">
          {rows.map((r) => (
            <button key={r.id} onClick={() => setPlaying(r)} className="flex w-full items-center gap-4 px-4 py-2.5 text-left hover:bg-white/[.02]">
              <Play size={14} className="text-brand" />
              <span className="w-44 font-mono text-xs text-slate-400">{fmtTs(r.started_at)}</span>
              <span className="flex-1 text-sm text-slate-200">{name(r.device_id)}</span>
              <Badge tone={r.trigger === "event" ? "red" : "brand"}>{titleCase(r.trigger)}</Badge>
              <span className="w-20 text-right font-mono text-xs text-slate-400">{fmtDur(dur(r))}</span>
              <span className="w-20 text-right text-xs text-slate-500">{r.frames} frames</span>
            </button>
          ))}
        </Card>
      )}

      {pages > 1 && (
        <div className="mt-5 flex items-center justify-center gap-3 text-sm text-slate-400">
          <Button variant="outline" disabled={page === 0} onClick={() => setPage(page - 1)}><ChevronLeft size={14} /> Newer</Button>
          <span>Page {page + 1} of {pages}</span>
          <Button variant="outline" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Older <ChevronRight size={14} /></Button>
        </div>
      )}

      <Modal open={!!playing} onClose={() => setPlaying(null)} wide title={playing && `${name(playing.device_id)} · ${fmtTs(playing.started_at)}`}
        footer={playing && <>
          {isAdmin(user) && <Button variant="ghost" className="mr-auto text-red-300" onClick={() => remove(playing)}><Trash2 size={14} /> Delete</Button>}
          <a href={authUrl(`/api/recordings/${playing.id}/video`)} download={`recording_${playing.id}.mp4`}><Button variant="outline"><Download size={14} /> Download</Button></a>
          <Button variant="primary" onClick={() => setPlaying(null)}>Close</Button>
        </>}>
        {playing && (
          <div className="grid gap-4 lg:grid-cols-[1fr_280px]">
            <video key={playing.id} controls autoPlay className="w-full rounded-lg bg-black" src={authUrl(`/api/recordings/${playing.id}/video`)} />
            <div>
              <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">Events in this clip</div>
              <div className={cn("max-h-80 space-y-0.5 overflow-y-auto")}>
                {linked.length === 0 && <div className="text-sm text-slate-500">No events recorded in this window.</div>}
                {linked.map((e) => <EventItem key={e.id} e={e} compact deviceName={name(playing.device_id)} onClick={() => go(`/alerts?event=${e.id}`)} />)}
              </div>
              <div className="mt-4 space-y-1 text-xs text-slate-500">
                <div>Trigger: {titleCase(playing.trigger)}</div><div>Duration: {fmtDur(dur(playing))}</div><div>Frames: {playing.frames}</div>
              </div>
            </div>
          </div>
        )}
      </Modal>
    </div>
  );
}
