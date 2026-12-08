// Alert case workflow client: every call returns the server's copy of the alert and pushes it into the
// live store, so lists, badges and the open drawer all update at once (other operators get it over WS).
import { toast } from "sonner";
import { CaseStatus, caseOf, Disposition, DISPOSITIONS, EventRow, post, QueueCounts } from "./api";
import { titleCase } from "./utils";

type Store = { applyUpdate: (e: EventRow) => void; refreshCounts: (d?: number) => void };

async function run<T>(fn: () => Promise<T>, ok: string, fail: string): Promise<T | null> {
  try { const r = await fn(); toast.success(ok); return r; } catch (e) { toast.error(fail, { description: (e as Error).message }); return null; }
}

export async function assign(store: Store, ev: EventRow, user: { id: number; username: string } | null) {
  const r = await run(() => post<EventRow>(`/api/events/${ev.id}/assign`, { user_id: user?.id ?? null }),
    user ? `Assigned to ${user.username}` : "Unassigned", "Could not assign the alert");
  if (r) store.applyUpdate(r);
  return r;
}

export async function escalate(store: Store, ev: EventRow, severity?: string, note?: string) {
  const r = await run(() => post<EventRow>(`/api/events/${ev.id}/escalate`, { severity, note }),
    `Escalated to ${titleCase(severity ?? "next level")}`, "Could not escalate");
  if (r) { store.applyUpdate(r); toast.message(`Severity is now ${r.severity.toUpperCase()}`, { description: "Notification channels were alerted again." }); }
  return r;
}

export async function setStatus(store: Store, ev: EventRow, status: CaseStatus, disposition?: Disposition, note?: string) {
  const label = status === "resolved" ? `Resolved as ${DISPOSITIONS.find((d) => d.value === disposition)?.label ?? "closed"}` : caseOf(ev) === "resolved" ? "Reopened" : `Marked ${titleCase(status)}`;
  const r = await run(() => post<EventRow>(`/api/events/${ev.id}/status`, { status, disposition, note }), label, "Could not update the alert");
  if (r) store.applyUpdate(r);
  return r;
}

export async function bulk(store: Store, ids: number[], action: "ack" | "assign" | "resolve" | "investigate", extra: { user_id?: number | null; disposition?: Disposition } = {}) {
  const verb = { ack: "Acknowledged", assign: "Assigned", resolve: "Resolved", investigate: "Moved to investigating" }[action];
  const r = await run(() => post<EventRow[]>("/api/events/bulk", { ids, action, ...extra }), `${verb} ${ids.length} alert${ids.length === 1 ? "" : "s"}`, "Bulk action failed");
  r?.forEach(store.applyUpdate);
  return r;
}

export const STATUS_STYLE: Record<CaseStatus, { label: string; cls: string; dot: string }> = {
  new: { label: "New", cls: "bg-red-500/10 text-red-300 ring-red-500/30", dot: "bg-red-400 animate-pulse" },
  acknowledged: { label: "Acknowledged", cls: "bg-amber-500/10 text-amber-300 ring-amber-500/30", dot: "bg-amber-400" },
  investigating: { label: "Investigating", cls: "bg-violet-500/10 text-violet-300 ring-violet-500/30", dot: "bg-violet-400" },
  resolved: { label: "Resolved", cls: "bg-emerald-500/10 text-emerald-300 ring-emerald-500/30", dot: "bg-emerald-400" },
};

/** "Threat level" for the overview gauge, from the active alert queue. */
export function threatLevel(c: QueueCounts | null) {
  const s = c?.by_severity ?? {};
  const score = Math.min(100, (s.critical ?? 0) * 30 + (s.high ?? 0) * 12 + (s.medium ?? 0) * 4 + (s.low ?? 0) * 1 + (c?.unacknowledged ?? 0) * 2);
  const level = score >= 75 ? { name: "SEVERE", color: "#ef4444" } : score >= 45 ? { name: "HIGH", color: "#fb923c" } : score >= 15 ? { name: "ELEVATED", color: "#fbbf24" } : { name: "NORMAL", color: "#34d399" };
  return { score, ...level };
}
