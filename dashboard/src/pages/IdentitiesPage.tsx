import { FormEvent, useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Ban, Cctv, Check, FingerprintPattern, GitMerge, Pencil, RefreshCw, Search, ShieldAlert, Split, Trash2, UserCheck, UserPlus, Watch } from "lucide-react";
import { toast } from "sonner";
import {
  api, ApiError, authUrl, del, DuplicateMatch, epochAgo, fmtDuration, fmtEpoch, Identity, IdentityConflictRow, IdentityDetail,
  IdentityStats, patch, post, timeAgo,
} from "@/lib/api";
import { canOperate, useAuth } from "@/lib/auth";
import { useApi } from "@/lib/hooks";
import { cn, titleCase } from "@/lib/utils";
import { Badge, Button, Card, Drawer, EmptyState, ErrorState, Field, Input, Modal, PageHeader, Select, SeverityBadge, Stat, Tabs, Textarea } from "@/components/ui";

/** What each kind of duplicate / inconsistency means, in operator language. */
const KIND: Record<string, { title: string; text: string }> = {
  duplicate_id: { title: "Possible duplicate ID", text: "These two IDs have similar faces. If they are the same person, merge them." },
  auto_merged: { title: "Merged automatically", text: "The faces matched strongly, so the IDs were merged. Split them again if this was wrong." },
  identity_clash: { title: "Same person twice in one frame", text: "Face recognition matched two people in one frame to the same enrolled person: a look-alike, a misidentification or a photo held up to the camera." },
  simultaneous: { title: "Seen in two places at once", text: "The same identity is on two cameras at the same moment that are too far apart to see the same spot." },
  impossible_travel: { title: "Impossible travel", text: "Seen on one camera and then another faster than a person can move between them." },
  wearable_mismatch: { title: "Wearable carried by someone else", text: "A wearable assigned to one person is moving with someone the cameras recognise as another person." },
  wearer_conflict: { title: "One person, two wearables far apart", text: "Two wearables assigned to the same person report positions far from each other." },
  device_clone: { title: "Device link used twice", text: "Two clients keep taking over the same device connection: the pairing link was probably copied." },
};
const kindInfo = (k: string) => KIND[k] ?? { title: titleCase(k), text: "" };
function fmtDetail(k: string, v: unknown): string {
  const n = Number(v);
  if (k === "distance_m") return n >= 1000 ? `Distance ${(n / 1000).toFixed(1)} km` : `Distance ${Math.round(n)} m`;
  if (k === "gap_seconds") return `Gap ${fmtDuration(n)}`;
  if (k === "speed_mps") return `Speed ${Math.round(n * 3.6)} km/h`;
  return `${titleCase(k)}: ${Array.isArray(v) ? v.join(", ") : String(v)}`;
}

function Thumb({ id, has, className, label }: { id: number; has: boolean; className?: string; label?: string }) {
  const [err, setErr] = useState(false);
  if (has && !err) return <img src={authUrl(`/api/identities/${id}/thumb`)} onError={() => setErr(true)} alt={label ?? `G${id}`} className={cn("object-cover", className)} />;
  return <div className={cn("grid place-items-center bg-gradient-to-br from-slate-700 to-slate-900 font-mono text-lg font-semibold text-slate-300", className)}>G{id}</div>;
}

function SightingThumb({ id, has }: { id: number; has: boolean }) {
  const [err, setErr] = useState(false);
  if (!has || err) return <div className="grid h-12 w-12 shrink-0 place-items-center rounded-md bg-slate-800 text-slate-500"><Cctv size={16} /></div>;
  return <img src={authUrl(`/api/identities/sightings/${id}/thumb`)} onError={() => setErr(true)} className="h-12 w-12 shrink-0 rounded-md object-cover" alt="" />;
}

function EnrollModal({ ident, onClose, onDone }: { ident: Identity | null; onClose: () => void; onDone: () => void }) {
  const [form, setForm] = useState({ name: "", category: "staff", notes: "" });
  const [dups, setDups] = useState<DuplicateMatch[] | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { setForm({ name: ident?.display_name ?? "", category: "staff", notes: "" }); setDups(null); }, [ident?.id]);
  async function submit(e: FormEvent | null, force = false) {
    e?.preventDefault();
    if (!ident) return;
    setBusy(true);
    try {
      await post(`/api/identities/${ident.id}/enroll`, { ...form, force });
      toast.success(`${form.name} enrolled`, { description: `${ident.global_id} is now recognised by face on every camera` });
      onDone(); onClose();
    } catch (err) {
      const body = (err as ApiError).body as { duplicates?: DuplicateMatch[] } | undefined;
      if ((err as ApiError).status === 409 && body?.duplicates) setDups(body.duplicates);
      else toast.error("Enrolment failed", { description: (err as Error).message });
    } finally { setBusy(false); }
  }
  return (
    <Modal open={!!ident} onClose={onClose} title={`Enrol ${ident?.global_id ?? ""} for face recognition`}
      footer={<><Button variant="ghost" onClick={onClose}>Cancel</Button>
        {dups ? <Button variant="danger" loading={busy} onClick={() => submit(null, true)}>Enrol anyway</Button>
          : <Button variant="primary" type="submit" form="enroll-id" loading={busy}>Enrol</Button>}</>}>
      <form id="enroll-id" onSubmit={(e) => submit(e)} className="space-y-4">
        <p className="text-sm text-slate-400">The face samples collected while this person was on camera become their enrolment. No photo upload is needed.</p>
        <div className="grid grid-cols-2 gap-3">
          <Field label="Full name"><Input required value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} /></Field>
          <Field label="List"><Select value={form.category} onChange={(e) => setForm({ ...form, category: e.target.value })}><option value="staff">Staff</option><option value="watchlist">Watchlist (alert)</option><option value="vip">VIP</option></Select></Field>
        </div>
        <Field label="Notes" hint="(optional)"><Textarea rows={2} value={form.notes} onChange={(e) => setForm({ ...form, notes: e.target.value })} /></Field>
        {dups && (
          <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-sm text-amber-200">
            <div className="mb-1 font-medium">This face already matches an enrolled person</div>
            {dups.map((d) => <div key={d.person_id}>{d.name}: similarity {d.similarity.toFixed(2)}</div>)}
            <div className="mt-1 text-amber-300/80">Enrolling again would create a duplicate. Check the People page first.</div>
          </div>
        )}
      </form>
    </Modal>
  );
}

function IdentityDrawer({ id, onClose, onChanged }: { id: number | null; onClose: () => void; onChanged: () => void }) {
  const { user } = useAuth();
  const { data: d, reload, error } = useApi<IdentityDetail>(id ? `/api/identities/${id}` : null, [id]);
  const [name, setName] = useState("");
  const [notes, setNotes] = useState("");
  const [picked, setPicked] = useState<number[]>([]);
  const [enrol, setEnrol] = useState<Identity | null>(null);
  useEffect(() => { setName(d?.name ?? ""); setNotes(d?.notes ?? ""); setPicked([]); }, [d?.id, d?.name, d?.notes]);
  const op = canOperate(user);
  const refresh = () => { reload(); onChanged(); };

  async function save() {
    await patch(`/api/identities/${d!.id}`, { name, notes });
    toast.success("Saved"); refresh();
  }
  async function split() {
    const r = await post<{ new: Identity }>(`/api/identities/${d!.id}/split`, { sighting_ids: picked });
    toast.success(`Split off as ${r.new.global_id}`, { description: "The two IDs are now marked as different people." });
    refresh();
  }
  async function forget() {
    if (!confirm(`Forget ${d!.global_id}? Its face signature, sightings and thumbnails are deleted.`)) return;
    await del(`/api/identities/${d!.id}`); toast(`${d!.global_id} forgotten`); onChanged(); onClose();
  }
  return (
    <Drawer open={!!id} onClose={onClose} title={d ? <span>{d.global_id}{d.display_name && <span className="text-slate-400"> · {d.display_name}</span>}</span> : "Identity"}
      actions={d && op && <Button size="sm" variant="ghost" className="text-red-300" onClick={forget}><Trash2 size={14} /> Forget</Button>}>
      {error && <ErrorState message={error} onRetry={reload} />}
      {d && (
        <div className="space-y-5">
          <div className="flex gap-4">
            <Thumb id={d.id} has={d.thumb} className="h-28 w-28 shrink-0 rounded-xl border border-line" />
            <div className="min-w-0 space-y-1.5 text-sm">
              <div className="flex flex-wrap gap-1.5">
                {d.person_id ? <Badge tone="green"><UserCheck size={12} /> Enrolled: {d.person_name}</Badge> : <Badge>Not enrolled</Badge>}
                {d.active_on.length > 0 && <Badge tone="brand">On camera now</Badge>}
                {d.has_face ? <Badge tone="violet">Face signature</Badge> : <Badge tone="amber">No face yet</Badge>}
              </div>
              <div className="text-slate-400">First seen {fmtEpoch(d.first_seen)}</div>
              <div className="text-slate-400">Last seen {epochAgo(d.last_seen)} · {d.devices.length} camera(s) · {d.face_obs} face samples</div>
              {d.distinct_from.length > 0 && <div className="text-xs text-slate-500">Known to be different from {d.distinct_from.slice(0, 8).map((x) => `G${x}`).join(", ")}{d.distinct_from.length > 8 ? "…" : ""}</div>}
            </div>
          </div>

          {op && (
            <div className="space-y-2 rounded-xl border border-line p-3">
              <div className="grid grid-cols-[1fr_auto] gap-2">
                <Input placeholder="Label, e.g. Courier in blue jacket" value={name} onChange={(e) => setName(e.target.value)} />
                <Button onClick={save}><Pencil size={14} /> Save</Button>
              </div>
              <Textarea rows={2} placeholder="Notes" value={notes} onChange={(e) => setNotes(e.target.value)} />
              {!d.person_id && <Button variant="primary" size="sm" disabled={!d.has_face} onClick={() => setEnrol(d)} title={d.has_face ? "" : "The face was never seen clearly"}><UserPlus size={14} /> Enrol for face recognition</Button>}
            </div>
          )}

          {d.wearables.length > 0 && (
            <div>
              <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">Linked devices</div>
              {d.wearables.map((w) => (
                <div key={w.id} className="flex items-center gap-2 py-1 text-sm text-slate-300">
                  <Watch size={14} className="text-slate-500" /> {w.name}
                  <span className="text-xs text-slate-500">{w.assigned ? "assigned wearer" : "seen moving with this person"}{w.last_seen && ` · ${timeAgo(w.last_seen)}`}</span>
                </div>
              ))}
            </div>
          )}

          {d.conflicts.length > 0 && (
            <div>
              <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">Duplicate checks</div>
              {d.conflicts.map((c) => (
                <div key={c.id} className="flex items-center gap-2 py-1 text-sm">
                  <SeverityBadge severity={c.severity} /> <span className="text-slate-300">{kindInfo(c.kind).title}</span>
                  {c.other && <span className="font-mono text-xs text-slate-500">with G{c.other}</span>}
                  <span className="ml-auto text-xs text-slate-500">{c.status} · {timeAgo(c.created_at)}</span>
                </div>
              ))}
            </div>
          )}

          <div>
            <div className="mb-2 flex items-center gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">Journey ({d.sightings.length} sightings)</span>
              {op && picked.length > 0 && picked.length < d.sightings.length &&
                <Button size="sm" className="ml-auto" onClick={split}><Split size={14} /> Split {picked.length} into a new ID</Button>}
            </div>
            {op && d.sightings.length > 1 && <div className="mb-2 text-xs text-slate-500">Tick sightings that are someone else, then split them off.</div>}
            <div className="space-y-1">
              {d.sightings.map((s) => (
                <label key={s.id} className={cn("flex items-center gap-3 rounded-lg p-1.5 hover:bg-white/[.03]", op && "cursor-pointer")}>
                  {op && d.sightings.length > 1 && <input type="checkbox" checked={picked.includes(s.id)} onChange={(e) => setPicked(e.target.checked ? [...picked, s.id] : picked.filter((x) => x !== s.id))} />}
                  <SightingThumb id={s.id} has={s.thumb} />
                  <div className="min-w-0 flex-1 text-sm">
                    <div className="truncate text-slate-200">{s.device_name || `Camera ${s.device_id}`}</div>
                    <div className="text-xs text-slate-500">{fmtEpoch(s.first)} · {fmtDuration(s.seconds)}{s.via !== "new" && ` · linked by ${s.via}`}</div>
                  </div>
                  {s.has_face && <Badge tone="violet">face</Badge>}
                </label>
              ))}
            </div>
          </div>
        </div>
      )}
      <EnrollModal ident={enrol} onClose={() => setEnrol(null)} onDone={refresh} />
    </Drawer>
  );
}

function ConflictCard({ c, onDone, op }: { c: IdentityConflictRow; onDone: () => void; op: boolean }) {
  const [busy, setBusy] = useState<string | null>(null);
  const info = kindInfo(c.kind);
  async function resolve(action: string) {
    setBusy(action);
    try {
      await post(`/api/identities/conflicts/${c.id}/resolve`, { action });
      toast.success(action === "merge" ? "Merged" : action === "distinct" ? "Marked as different people" : "Dismissed");
      onDone();
    } catch (e) { toast.error((e as Error).message); } finally { setBusy(null); }
  }
  const pair = c.identity_a && c.identity_b;
  const details = Object.entries(c.data).filter(([k, v]) => v !== null && v !== undefined && !["conflict_id", "identity_a", "identity_b", "device_a", "device_b", "reason", "global_id", "name", "person_name"].includes(k));
  return (
    <Card className="p-4">
      <div className="flex flex-wrap items-start gap-3">
        <ShieldAlert size={18} className="mt-0.5 text-amber-400" />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2"><span className="font-medium text-white">{info.title}</span><SeverityBadge severity={c.severity} />
            {c.status !== "open" && <Badge>{c.status}</Badge>}<span className="text-xs text-slate-500">{timeAgo(c.created_at)}</span></div>
          <div className="mt-1 text-sm text-slate-400">{info.text}</div>
          <div className="mt-2 flex flex-wrap items-center gap-3 text-sm text-slate-300">
            {[c.identity_a, c.identity_b].filter(Boolean).map((g) => (
              <a key={g!.id} href={`/identities?id=${g!.id}`} className="flex items-center gap-2 rounded-lg border border-line p-1.5 pr-3 hover:border-brand/40">
                <Thumb id={g!.id} has={g!.thumb} className="h-12 w-12 rounded-md" />
                <div><div className="font-mono text-xs">{g!.global_id}{g!.merged && " (merged)"}</div><div className="text-xs text-slate-400">{g!.display_name ?? "unnamed"}</div></div>
              </a>
            ))}
            {pair && c.score != null && <span className="font-mono text-xs text-slate-400">similarity {c.score.toFixed(2)}</span>}
            {(c.device_a || c.device_b) && <span className="text-xs text-slate-400"><Cctv size={12} className="inline" /> {[c.device_a?.name, c.device_b?.name].filter(Boolean).join(" ↔ ")}</span>}
            {(c.person_a || c.person_b) && !pair && <span className="text-xs text-slate-400">{[c.person_a?.name, c.person_b?.name].filter(Boolean).join(" / ")}</span>}
          </div>
          {details.length > 0 && <div className="mt-1 text-xs text-slate-500">{details.map(([k, v]) => fmtDetail(k, v)).join(" · ")}</div>}
        </div>
        {op && c.status === "open" && (
          <div className="flex flex-wrap gap-2">
            {pair && <Button size="sm" variant="primary" loading={busy === "merge"} onClick={() => resolve("merge")}><GitMerge size={14} /> Same person, merge</Button>}
            {pair && <Button size="sm" loading={busy === "distinct"} onClick={() => resolve("distinct")}><Ban size={14} /> Different people</Button>}
            <Button size="sm" variant="ghost" loading={busy === "dismiss"} onClick={() => resolve("dismiss")}><Check size={14} /> Dismiss</Button>
          </div>
        )}
      </div>
    </Card>
  );
}

export default function IdentitiesPage() {
  const { user } = useAuth();
  const op = canOperate(user);
  const [params, setParams] = useSearchParams();
  const [tab, setTab] = useState<"ids" | "conflicts">(params.get("tab") === "conflicts" ? "conflicts" : "ids");
  const [q, setQ] = useState("");
  const [named, setNamed] = useState("any");
  const [onlyLive, setOnlyLive] = useState(false);
  const [cstatus, setCstatus] = useState("open");
  const [sel, setSel] = useState<number[]>([]);
  const openId = Number(params.get("id")) || null;
  const listUrl = `/api/identities?limit=300&named=${named}&active=${onlyLive}&q=${encodeURIComponent(q)}`;
  const { data: list, reload, error, loading } = useApi<{ total: number; items: Identity[] }>(listUrl, [listUrl]);
  const { data: stats, reload: reloadStats } = useApi<IdentityStats>("/api/identities/stats");
  const { data: conflicts = [], reload: reloadConflicts } = useApi<IdentityConflictRow[]>(`/api/identities/conflicts?status=${cstatus}`, [cstatus]);
  const reloadAll = () => { reload(); reloadStats(); reloadConflicts(); };
  useEffect(() => { const t = setInterval(reloadAll, 10000); return () => clearInterval(t); });

  async function mergeSelected() {
    const [keep, ...absorb] = [...sel].sort((a, b) => a - b); // the oldest ID survives
    if (!confirm(`Merge ${absorb.map((x) => `G${x}`).join(", ")} into G${keep}?`)) return;
    await post("/api/identities/merge", { keep, absorb });
    toast.success(`Merged into G${keep}`); setSel([]); reloadAll();
  }
  async function scan() {
    const r = await post<{ actions: unknown[] }>("/api/identities/scan");
    toast(`Duplicate scan done`, { description: `${r.actions.length} automatic merge(s)` }); reloadAll();
  }
  const items = list?.items ?? [];
  return (
    <div className="p-4 lg:p-6">
      <PageHeader title="Identities" subtitle="Everyone the cameras have seen, with one persistent ID per person across cameras and days" icon={<FingerprintPattern size={20} />}
        actions={op && <Button onClick={scan}><RefreshCw size={15} /> Check for duplicates</Button>} />
      <div className="mb-5 grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat label="Identities" value={stats?.identities ?? "—"} icon={<FingerprintPattern size={18} />} hint={stats && `${stats.seen_24h} seen in 24 h`} />
        <Stat label="On camera now" value={stats?.on_camera_now ?? "—"} icon={<Cctv size={18} />} tone="green" />
        <Stat label="Named / enrolled" value={stats ? `${stats.named} / ${stats.enrolled}` : "—"} icon={<UserCheck size={18} />} tone="violet" />
        <Stat label="Open duplicate checks" value={stats?.open_conflicts ?? "—"} icon={<ShieldAlert size={18} />} tone={stats?.open_conflicts ? "amber" : "brand"} />
      </div>
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <Tabs value={tab} onChange={(v) => { setTab(v); setParams(v === "conflicts" ? { tab: v } : {}); }}
          tabs={[{ value: "ids", label: "All identities", count: list?.total }, { value: "conflicts", label: "Duplicates & conflicts", count: stats?.open_conflicts }]} />
        {tab === "ids" ? (<>
          <div className="relative w-64"><Search size={15} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" /><Input className="pl-9" placeholder="Search G-number, name or notes" value={q} onChange={(e) => setQ(e.target.value)} /></div>
          <Select className="w-40" value={named} onChange={(e) => setNamed(e.target.value)}><option value="any">Everyone</option><option value="named">Named</option><option value="unnamed">Unnamed</option><option value="enrolled">Enrolled</option></Select>
          <label className="flex items-center gap-2 text-sm text-slate-300"><input type="checkbox" checked={onlyLive} onChange={(e) => setOnlyLive(e.target.checked)} /> On camera now</label>
          {op && sel.length >= 2 && <Button variant="primary" className="ml-auto" onClick={mergeSelected}><GitMerge size={15} /> Merge {sel.length} selected</Button>}
        </>) : (
          <Select className="w-40" value={cstatus} onChange={(e) => setCstatus(e.target.value)}><option value="open">Open</option><option value="all">All</option><option value="merged">Merged</option><option value="distinct">Different people</option><option value="dismissed">Dismissed</option></Select>
        )}
      </div>

      {tab === "ids" ? (
        error ? <ErrorState message={error} onRetry={reload} /> : !loading && items.length === 0 ? (
          <EmptyState icon={<FingerprintPattern size={22} />} title="No identities yet">
            Every person a camera sees gets an ID like G12 that follows them across cameras. They appear here as soon as someone walks past a camera.
          </EmptyState>
        ) : (
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4 2xl:grid-cols-6">
            {items.map((g) => (
              <div key={g.id} className={cn("group relative overflow-hidden rounded-xl border bg-bg-panel/70 transition hover:border-brand/40 hover:shadow-glow", sel.includes(g.id) ? "border-brand" : "border-line")}>
                {op && <input type="checkbox" aria-label={`Select ${g.global_id}`} className="absolute right-2 top-2 z-10 h-4 w-4" checked={sel.includes(g.id)} onChange={(e) => setSel(e.target.checked ? [...sel, g.id] : sel.filter((x) => x !== g.id))} />}
                <button className="block w-full text-left" onClick={() => setParams({ id: String(g.id) })}>
                  <div className="relative aspect-square"><Thumb id={g.id} has={g.thumb} className="h-full w-full" />
                    <span className="absolute left-2 top-2 flex gap-1">
                      <Badge tone="slate" className="font-mono">{g.global_id}</Badge>
                      {g.active_on.length > 0 && <Badge tone="green">live</Badge>}
                    </span>
                    {(g.open_conflicts ?? 0) > 0 && <span className="absolute bottom-2 left-2"><Badge tone="amber"><ShieldAlert size={11} /> check</Badge></span>}
                  </div>
                  <div className="p-3">
                    <div className="truncate text-sm font-medium text-white">{g.display_name ?? <span className="text-slate-400">Unnamed</span>}</div>
                    <div className="text-xs text-slate-500">{epochAgo(g.last_seen)} · {g.devices.length} cam{g.devices.length === 1 ? "" : "s"}{g.person_id ? " · enrolled" : ""}</div>
                  </div>
                </button>
              </div>
            ))}
          </div>
        )
      ) : (
        conflicts.length === 0 ? (
          <EmptyState icon={<ShieldAlert size={22} />} title="Nothing to review">
            The system checks for the same person under two IDs, the same face in two places at once, impossible travel between cameras, duplicate enrolments, and wearables or device links used by someone else.
          </EmptyState>
        ) : <div className="space-y-3">{conflicts.map((c) => <ConflictCard key={c.id} c={c} op={op} onDone={reloadAll} />)}</div>
      )}
      <IdentityDrawer id={openId} onClose={() => setParams(tab === "conflicts" ? { tab: "conflicts" } : {})} onChanged={reloadAll} />
    </div>
  );
}
