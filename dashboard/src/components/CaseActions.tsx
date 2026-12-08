// Operator controls for an alert case: status chip, stepper, assign / escalate / resolve menus and the
// case timeline with notes. Used by the alert queue rows, the alert drawer and the overview queue.
import { FormEvent, useEffect, useState } from "react";
import { ArrowUpCircle, CheckCircle2, CircleDot, MessageSquarePlus, RotateCcw, Search, ShieldAlert, UserCheck, UserMinus, UserPlus, XCircle } from "lucide-react";
import { Activity, api, caseOf, CaseStatus, DirectoryUser, DISPOSITIONS, EventRow, fmtTs, post, timeAgo } from "@/lib/api";
import { assign, escalate, setStatus, STATUS_STYLE } from "@/lib/cases";
import { useAuth } from "@/lib/auth";
import { useApi } from "@/lib/hooks";
import { useLive, useLiveStore } from "@/lib/live";
import { cn, SEVERITIES, titleCase } from "@/lib/utils";
import { Avatar, Button, Menu, MenuItem, MenuLabel, MenuSep, Textarea } from "./ui";

let dirCache: { at: number; p: Promise<DirectoryUser[]> } | null = null;
/** Operators alerts can be assigned to (one shared request for every row on the page, refreshed each minute). */
export function useDirectory() {
  const [list, setList] = useState<DirectoryUser[]>([]);
  useEffect(() => {
    if (!dirCache || Date.now() - dirCache.at > 60000) dirCache = { at: Date.now(), p: api<DirectoryUser[]>("/api/users/directory").catch(() => []) };
    let live = true;
    dirCache.p.then((d) => live && setList(d));
    return () => { live = false; };
  }, []);
  return list;
}

export function CaseStatusBadge({ ev, className }: { ev: EventRow; className?: string }) {
  const st = STATUS_STYLE[caseOf(ev)];
  return (
    <span className={cn("inline-flex items-center gap-1.5 whitespace-nowrap rounded-full px-2 py-0.5 text-[11px] font-medium ring-1 ring-inset", st.cls, className)}>
      <span className={cn("h-1.5 w-1.5 rounded-full", st.dot)} />{st.label}
      {ev.disposition && caseOf(ev) === "resolved" && <span className="opacity-70">· {DISPOSITIONS.find((d) => d.value === ev.disposition)?.label}</span>}
    </span>
  );
}

const STEPS: CaseStatus[] = ["new", "acknowledged", "investigating", "resolved"];
export function CaseStepper({ ev }: { ev: EventRow }) {
  const cur = STEPS.indexOf(caseOf(ev));
  return (
    <ol className="flex items-center">
      {STEPS.map((s, i) => (
        <li key={s} className="flex flex-1 items-center last:flex-none">
          <div className="flex flex-col items-center gap-1">
            <span className={cn("grid h-6 w-6 place-items-center rounded-full border text-[10px] font-bold transition-all duration-500",
              i < cur ? "border-emerald-400/60 bg-emerald-500/20 text-emerald-300" : i === cur ? "scale-110 border-brand bg-brand/20 text-brand shadow-glow" : "border-line-strong text-slate-500")}>
              {i < cur ? "✓" : i + 1}
            </span>
            <span className={cn("text-[10px] uppercase tracking-wider", i === cur ? "text-white" : "text-slate-500")}>{STATUS_STYLE[s].label}</span>
          </div>
          {i < STEPS.length - 1 && <span className={cn("mx-1 mb-4 h-0.5 flex-1 rounded transition-colors duration-500", i < cur ? "bg-emerald-500/50" : "bg-line")} />}
        </li>
      ))}
    </ol>
  );
}

export function AssignMenu({ ev, compact }: { ev: EventRow; compact?: boolean }) {
  const store = useLiveStore();
  const { user } = useAuth();
  const people = useDirectory();
  const [q, setQ] = useState("");
  const owner = people.find((p) => p.id === ev.assigned_to);
  return (
    <Menu trigger={() => compact ? (
      <button type="button" title={owner ? `Assigned to ${owner.username}` : "Assign"} aria-label={owner ? `Assigned to ${owner.username}, change` : "Assign alert"} className="rounded-full transition hover:scale-110">
        {owner ? <Avatar name={owner.username} size={26} /> : <span className="grid h-[26px] w-[26px] place-items-center rounded-full border border-dashed border-slate-600 text-slate-500 hover:border-brand hover:text-brand"><UserPlus size={13} /></span>}
      </button>
    ) : (
      <Button size="sm" variant="outline">{owner ? <><Avatar name={owner.username} size={18} /> {owner.username}</> : <><UserPlus size={14} /> Assign</>}</Button>
    )}>
      {(close) => (
        <>
          {user && ev.assigned_to !== user.id && <MenuItem icon={<UserCheck size={14} />} hint="Take ownership of this alert" onClick={() => { close(); assign(store, ev, user); }}>Assign to me</MenuItem>}
          {people.length > 4 && (
            <div className="relative px-1 py-1"><Search size={13} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-slate-500" />
              <input autoFocus value={q} onChange={(e) => setQ(e.target.value)} placeholder="Find operator…" className="h-8 w-full rounded-md border border-line bg-bg-soft pl-8 pr-2 text-xs text-slate-100 focus:outline-none" /></div>
          )}
          <MenuLabel>Operators</MenuLabel>
          <div className="max-h-56 overflow-y-auto">
            {people.filter((p) => p.username.toLowerCase().includes(q.toLowerCase())).map((p) => (
              <MenuItem key={p.id} active={p.id === ev.assigned_to} icon={<Avatar name={p.username} size={18} />} hint={titleCase(p.role)} onClick={() => { close(); assign(store, ev, p); }}>{p.username}</MenuItem>
            ))}
          </div>
          {ev.assigned_to && <><MenuSep /><MenuItem icon={<UserMinus size={14} />} onClick={() => { close(); assign(store, ev, null); }}>Unassign</MenuItem></>}
        </>
      )}
    </Menu>
  );
}

export function EscalateMenu({ ev, size = "sm" }: { ev: EventRow; size?: "sm" | "icon" }) {
  const store = useLiveStore();
  const cur = SEVERITIES.indexOf(ev.severity as (typeof SEVERITIES)[number]);
  return (
    <Menu trigger={() => size === "icon"
      ? <button type="button" aria-label="Escalate" title="Escalate" className="grid h-8 w-8 place-items-center rounded-md text-orange-300 transition hover:bg-orange-500/10"><ArrowUpCircle size={16} /></button>
      : <Button size="sm" variant="outline" className="border-orange-500/40 text-orange-200 hover:bg-orange-500/10"><ArrowUpCircle size={14} /> Escalate</Button>}>
      {(close) => (
        <>
          <MenuLabel>Raise severity and re-notify</MenuLabel>
          {SEVERITIES.slice(cur + 1).map((s) => (
            <MenuItem key={s} icon={<ShieldAlert size={14} className={s === "critical" ? "text-red-400" : s === "high" ? "text-orange-400" : "text-amber-400"} />}
              hint={s === "critical" ? "Pages every on-call channel" : undefined} onClick={() => { close(); escalate(store, ev, s); }}>{titleCase(s)}</MenuItem>
          ))}
          {cur >= SEVERITIES.length - 1 && <div className="px-3 py-2 text-xs text-slate-500">Already critical.</div>}
        </>
      )}
    </Menu>
  );
}

export function ResolveMenu({ ev, size = "sm" }: { ev: EventRow; size?: "sm" | "icon" }) {
  const store = useLiveStore();
  if (caseOf(ev) === "resolved") {
    return <Button size="sm" variant="outline" onClick={() => setStatus(store, ev, "investigating")}><RotateCcw size={14} /> Reopen</Button>;
  }
  return (
    <Menu trigger={() => size === "icon"
      ? <button type="button" aria-label="Resolve" title="Resolve" className="grid h-8 w-8 place-items-center rounded-md text-emerald-300 transition hover:bg-emerald-500/10"><CheckCircle2 size={16} /></button>
      : <Button size="sm" variant="success"><CheckCircle2 size={14} /> Resolve</Button>}>
      {(close) => (
        <>
          <MenuLabel>Close this alert as</MenuLabel>
          {DISPOSITIONS.map((d) => (
            <MenuItem key={d.value} hint={d.hint} icon={d.value === "false_alarm" ? <XCircle size={14} className="text-slate-400" /> : d.value === "true_alarm" ? <ShieldAlert size={14} className="text-red-400" /> : <CircleDot size={14} />}
              onClick={() => { close(); setStatus(store, ev, "resolved", d.value); }}>{d.label}</MenuItem>
          ))}
        </>
      )}
    </Menu>
  );
}

const KIND_TEXT: Record<string, (a: Activity) => string> = {
  ack: () => "acknowledged the alert",
  assign: (a) => (a.data.assignee ? `assigned it to ${a.data.assignee}` : "unassigned it"),
  escalate: (a) => `escalated ${titleCase(String(a.data.from ?? ""))} → ${titleCase(String(a.data.to ?? ""))}`,
  status: (a) => `set status to ${titleCase(String(a.data.status ?? ""))}`,
  resolve: (a) => `resolved it as ${DISPOSITIONS.find((d) => d.value === a.data.disposition)?.label ?? "closed"}`,
  reopen: () => "reopened the alert",
  note: () => "added a note",
};
const KIND_DOT: Record<string, string> = { ack: "bg-amber-400", assign: "bg-sky-400", escalate: "bg-orange-500", status: "bg-violet-400", resolve: "bg-emerald-400", reopen: "bg-slate-400", note: "bg-brand" };

export function CaseTimeline({ ev, canEdit }: { ev: EventRow; canEdit: boolean }) {
  const rev = useLive((s) => s.activityRev[ev.id] ?? 0);
  const { data: items = [], reload } = useApi<Activity[]>(`/api/events/${ev.id}/activity`, [rev]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!text.trim()) return;
    setBusy(true);
    try { await post(`/api/events/${ev.id}/notes`, { text }); setText(""); reload(); } finally { setBusy(false); }
  }
  return (
    <div>
      <ol className="relative space-y-3 border-l border-line pl-5">
        <li className="relative">
          <span className="absolute -left-[25px] top-1 h-2.5 w-2.5 rounded-full bg-red-500 ring-4 ring-bg-panel" />
          <div className="text-xs text-slate-400"><b className="text-slate-200">System</b> raised {titleCase(ev.type)} · <span title={fmtTs(ev.ts)}>{timeAgo(ev.ts)}</span></div>
        </li>
        {items.map((a) => (
          <li key={a.id} className="relative animate-fade-in">
            <span className={cn("absolute -left-[25px] top-1 h-2.5 w-2.5 rounded-full ring-4 ring-bg-panel", KIND_DOT[a.kind] ?? "bg-slate-400")} />
            <div className="text-xs text-slate-400"><b className="text-slate-200">{a.username ?? "system"}</b> {(KIND_TEXT[a.kind] ?? (() => a.kind))(a)} · <span title={fmtTs(a.ts)}>{timeAgo(a.ts)}</span></div>
            {a.text && a.kind !== "ack" && !(a.kind === "assign" && a.text.startsWith("Assigned to")) && a.text !== "Reopened" && a.text !== "Unassigned" && (
              <div className={cn("mt-1 whitespace-pre-wrap rounded-lg px-3 py-2 text-sm", a.kind === "note" ? "border border-line bg-bg-soft/70 text-slate-200" : "text-slate-300")}>{a.text}</div>
            )}
          </li>
        ))}
      </ol>
      {canEdit && (
        <form onSubmit={submit} className="mt-4 flex items-end gap-2">
          <Textarea aria-label="Add a note" rows={2} value={text} onChange={(e) => setText(e.target.value)} placeholder="Add a note for the team (actions taken, who was called…)"
            onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) submit(e as unknown as FormEvent); }} className="min-h-[44px] flex-1 resize-y" />
          <Button type="submit" variant="primary" size="md" loading={busy} disabled={!text.trim()}><MessageSquarePlus size={15} /> Note</Button>
        </form>
      )}
    </div>
  );
}
