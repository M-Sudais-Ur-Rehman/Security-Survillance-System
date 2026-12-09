import { DragEvent, FormEvent, useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { ImagePlus, Search, Trash2, UserPlus, UserSquare2, X } from "lucide-react";
import { toast } from "sonner";
import { api, ApiError, authUrl, del, DuplicateMatch, EventRow, Person, timeAgo } from "@/lib/api";
import { canOperate, useAuth } from "@/lib/auth";
import { useApi } from "@/lib/hooks";
import { go, useLive } from "@/lib/live";
import { cn, titleCase } from "@/lib/utils";
import { Badge, Button, ErrorState, Drawer, EmptyState, Field, Input, Modal, PageHeader, Select, Tabs, Textarea } from "@/components/ui";
import EventItem from "@/components/EventItem";

const CAT_TONE: Record<string, "red" | "green" | "violet" | "slate"> = { watchlist: "red", staff: "green", vip: "violet" };

function Avatar({ p, className }: { p: Person; className?: string }) {
  const [err, setErr] = useState(false);
  if (p.face_count > 0 && !err) return <img src={authUrl(`/api/persons/${p.id}/photo`)} onError={() => setErr(true)} className={cn("object-cover", className)} alt={p.name} />;
  return <div className={cn("grid place-items-center bg-gradient-to-br from-slate-700 to-slate-900 text-2xl font-semibold uppercase text-slate-300", className)}>{p.name.slice(0, 2)}</div>;
}

function EnrollModal({ open, onClose, onDone }: { open: boolean; onClose: () => void; onDone: () => void }) {
  const [form, setForm] = useState({ name: "", category: "watchlist", notes: "" });
  const [files, setFiles] = useState<File[]>([]);
  const [busy, setBusy] = useState(false);
  const [drag, setDrag] = useState(false);
  const [dup, setDup] = useState<{ message: string; duplicates: DuplicateMatch[] } | null>(null);
  const add = (fl: FileList | null) => fl && setFiles((f) => [...f, ...Array.from(fl).filter((x) => x.type.startsWith("image/"))].slice(0, 8));
  const previews = useMemo(() => files.map((f) => URL.createObjectURL(f)), [files]);
  async function submit(e: FormEvent | null, force = false) {
    e?.preventDefault();
    if (!files.length) return toast.error("Add at least one face photo");
    setBusy(true);
    const fd = new FormData();
    fd.set("name", form.name); fd.set("category", form.category); fd.set("notes", form.notes);
    files.forEach((f) => fd.append("photos", f));
    if (force) fd.set("force", "true");
    try {
      await api("/api/persons", { method: "POST", body: fd });
      toast.success(`${form.name} enrolled`, { description: `${files.length} photo(s) processed` });
      setForm({ name: "", category: "watchlist", notes: "" }); setFiles([]); setDup(null); onDone(); onClose();
    } catch (err) {
      const body = (err as ApiError).body as { duplicates?: DuplicateMatch[] } | undefined;
      if ((err as ApiError).status === 409) setDup({ message: (err as Error).message, duplicates: body?.duplicates ?? [] });
      else toast.error("Enrolment failed", { description: (err as Error).message });
    }
    finally { setBusy(false); }
  }
  return (
    <Modal open={open} onClose={onClose} title="Enrol a person" footer={<><Button variant="ghost" onClick={onClose}>Cancel</Button>{dup ? <Button variant="danger" loading={busy} onClick={() => submit(null, true)}>Enrol anyway</Button> : <Button variant="primary" type="submit" form="enroll" loading={busy}>Enrol</Button>}</>}>
      <form id="enroll" onSubmit={(e) => submit(e)} className="space-y-4">
        <div className="grid grid-cols-2 gap-3">
          <Field label="Full name"><Input required value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} placeholder="Jane Doe" /></Field>
          <Field label="List"><Select value={form.category} onChange={(e) => setForm({ ...form, category: e.target.value })}><option value="watchlist">Watchlist (alert)</option><option value="staff">Staff</option><option value="vip">VIP</option></Select></Field>
        </div>
        <Field label="Notes" hint="(optional)"><Textarea rows={2} value={form.notes} onChange={(e) => setForm({ ...form, notes: e.target.value })} placeholder="Reason for listing, contact, etc." /></Field>
        <div
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
          onDrop={(e: DragEvent) => { e.preventDefault(); setDrag(false); add(e.dataTransfer.files); }}
          className={cn("rounded-xl border-2 border-dashed p-5 text-center transition", drag ? "border-brand bg-brand/5" : "border-line-strong/60")}>
          <ImagePlus className="mx-auto text-slate-500" size={26} />
          <div className="mt-2 text-sm text-slate-300">Drop 3–5 clear face photos from different angles</div>
          <label className="mt-2 inline-block cursor-pointer text-sm text-brand hover:underline">or browse<input type="file" accept="image/*" multiple hidden onChange={(e) => add(e.target.files)} /></label>
        </div>
        {dup && (
          <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-sm text-amber-200">
            <div className="font-medium">{dup.message}</div>
            {dup.duplicates.map((d) => <div key={d.person_id}>Already enrolled: {d.name} (similarity {d.similarity.toFixed(2)})</div>)}
            <div className="mt-1 text-amber-300/80">Change the photos, or enrol anyway if you are sure this is a different person.</div>
          </div>
        )}
        {files.length > 0 && (
          <div className="grid grid-cols-4 gap-2">
            {previews.map((u, i) => (
              <div key={u} className="group relative aspect-square overflow-hidden rounded-lg border border-line">
                <img src={u} className="h-full w-full object-cover" />
                <button type="button" aria-label="Remove photo" onClick={() => setFiles(files.filter((_, j) => j !== i))} className="absolute right-1 top-1 rounded bg-black/70 p-0.5 text-white opacity-0 group-hover:opacity-100"><X size={12} /></button>
              </div>
            ))}
          </div>
        )}
      </form>
    </Modal>
  );
}

export default function PeoplePage() {
  const { user } = useAuth();
  const devices = useLive((s) => s.devices);
  const { data: persons = [], reload, loading, error } = useApi<Person[]>("/api/persons");
  const { data: dupPairs = [] } = useApi<{ person_a: number; name_a: string; person_b: number; name_b: string; similarity: number }[]>("/api/persons/duplicates", [persons.length]);
  const [cat, setCat] = useState("all");
  const [q, setQ] = useState("");
  const [enroll, setEnroll] = useState(false);
  const [sel, setSel] = useState<Person | null>(null);
  const [params] = useSearchParams(); // ?person=<id> from an alert's "Person profile"
  useEffect(() => { const want = Number(params.get("person")); if (want && !sel) setSel(persons.find((p) => p.id === want) ?? null); }, [persons]); // eslint-disable-line react-hooks/exhaustive-deps
  const { data: sightings = [] } = useApi<EventRow[]>(sel ? `/api/events?person_id=${sel.id}&limit=100` : null, [sel?.id]);
  const shown = persons.filter((p) => (cat === "all" || p.category === cat) && p.name.toLowerCase().includes(q.toLowerCase()));
  const count = (c: string) => persons.filter((p) => p.category === c).length;

  async function remove(p: Person) {
    if (!confirm(`Remove ${p.name} and all face data?`)) return;
    await del(`/api/persons/${p.id}`); toast(`${p.name} removed`); setSel(null); reload();
  }

  return (
    <div className="p-4 lg:p-6">
      <PageHeader title="People" subtitle="Face recognition gallery: watchlist, staff and VIPs" icon={<UserSquare2 size={20} />}
        actions={canOperate(user) && <Button variant="primary" onClick={() => setEnroll(true)}><UserPlus size={15} /> Enrol person</Button>} />
      {dupPairs.length > 0 && (
        <div className="mb-4 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-sm text-amber-200">
          <div className="font-medium">Possible duplicate enrolments</div>
          {dupPairs.slice(0, 5).map((d) => <div key={`${d.person_a}-${d.person_b}`}>{d.name_a} and {d.name_b} have matching faces (similarity {d.similarity.toFixed(2)}). Remove one, or check their photos.</div>)}
        </div>
      )}
      <div className="mb-5 flex flex-wrap items-center gap-3">
        <Tabs value={cat} onChange={setCat} tabs={[{ value: "all", label: "All", count: persons.length }, { value: "watchlist", label: "Watchlist", count: count("watchlist") }, { value: "staff", label: "Staff", count: count("staff") }, { value: "vip", label: "VIP", count: count("vip") }]} />
        <div className="relative w-64"><Search size={15} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" /><Input className="pl-9" placeholder="Search by name" value={q} onChange={(e) => setQ(e.target.value)} /></div>
      </div>
      {error ? <ErrorState message={error} onRetry={reload} /> : !loading && shown.length === 0 ? (
        <EmptyState icon={<UserSquare2 size={22} />} title={persons.length ? "No matches" : "No one enrolled yet"} action={canOperate(user) && !persons.length && <Button variant="primary" onClick={() => setEnroll(true)}>Enrol the first person</Button>}>
          Enrolled faces are matched on every camera in real time. Watchlist matches raise alerts.
        </EmptyState>
      ) : (
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4 2xl:grid-cols-6">
          {shown.map((p) => (
            <button key={p.id} onClick={() => setSel(p)} className="group overflow-hidden rounded-xl border border-line bg-bg-panel/70 text-left transition hover:border-brand/40 hover:shadow-glow">
              <div className="relative aspect-square"><Avatar p={p} className="h-full w-full" />
                <span className="absolute left-2 top-2"><Badge tone={CAT_TONE[p.category] ?? "slate"}>{titleCase(p.category)}</Badge></span></div>
              <div className="p-3"><div className="truncate text-sm font-medium text-white">{p.name}</div><div className="text-xs text-slate-500">{p.face_count} face sample{p.face_count === 1 ? "" : "s"}</div></div>
            </button>
          ))}
        </div>
      )}
      <EnrollModal open={enroll} onClose={() => setEnroll(false)} onDone={reload} />
      <Drawer open={!!sel} onClose={() => setSel(null)} title={sel?.name}
        actions={sel && canOperate(user) && <Button size="sm" variant="ghost" className="text-red-300" onClick={() => remove(sel)}><Trash2 size={14} /> Remove</Button>}>
        {sel && (
          <div className="space-y-4">
            <div className="flex gap-4">
              <Avatar p={sel} className="h-28 w-28 rounded-xl border border-line" />
              <div className="space-y-1.5 text-sm">
                <Badge tone={CAT_TONE[sel.category] ?? "slate"}>{titleCase(sel.category)}</Badge>
                <div className="text-slate-400">{sel.face_count} enrolled face sample(s)</div>
                <div className="text-slate-400">{sightings.length} sighting(s) on record{sightings[0] && `, last ${timeAgo(sightings[0].ts)}`}</div>
                {sel.notes && <div className="text-slate-300">{sel.notes}</div>}
              </div>
            </div>
            <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">Sightings</div>
            <div className="space-y-0.5">
              {sightings.length === 0 && <div className="text-sm text-slate-500">Not seen by any camera yet.</div>}
              {sightings.map((e) => <EventItem key={e.id} e={e} deviceName={devices.find((d) => d.id === e.device_id)?.name} onClick={() => go(`/alerts?event=${e.id}`)} />)}
            </div>
          </div>
        )}
      </Drawer>
    </div>
  );
}
