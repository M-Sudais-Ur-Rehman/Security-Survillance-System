import { useMemo, useState } from "react";
import { Download, RefreshCw, ScrollText, Search } from "lucide-react";
import { AuditRow, fmtTs } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import { cn, download } from "@/lib/utils";
import { Badge, Button, Card, EmptyState, ErrorState, Field, Input, PageHeader, Select, Table } from "@/components/ui";

const GROUPS = ["", "auth", "event", "device", "person", "rule", "geofence", "route", "recording", "user", "model", "dataset"];
const tone = (a: string) => a.startsWith("auth.login_failed") ? "red" : a.endsWith("delete") ? "red" : a.startsWith("auth") ? "brand" : a.startsWith("event") ? "green" : a.startsWith("user") || a.startsWith("model") ? "violet" : "slate";

export default function AuditPage() {
  const [f, setF] = useState({ action: "", user: "", since: "", q: "" });
  const query = useMemo(() => {
    const p = new URLSearchParams({ limit: "1000" });
    if (f.action) p.set("action", f.action);
    if (f.user) p.set("user", f.user);
    if (f.since) p.set("since", new Date(f.since).toISOString());
    return p.toString();
  }, [f.action, f.user, f.since]);
  const { data: rows = [], loading, error, reload } = useApi<AuditRow[]>(`/api/audit?${query}`);
  const shown = rows.filter((r) => !f.q || `${r.action} ${r.path} ${r.username} ${r.ip} ${r.detail}`.toLowerCase().includes(f.q.toLowerCase()));
  const users = [...new Set(rows.map((r) => r.username).filter(Boolean))] as string[];
  const failedLogins = rows.filter((r) => r.action === "auth.login_failed").length;

  function exportCsv() {
    const head = "time,user,action,method,path,status,ip,detail";
    download(`audit_log_${new Date().toISOString().slice(0, 10)}.csv`,
      [head, ...shown.map((r) => [new Date(r.ts).toISOString(), r.username ?? "", r.action, r.method, r.path, r.status, r.ip ?? "", r.detail ?? ""].map((v) => `"${String(v).replace(/"/g, '""')}"`).join(","))].join("\n"));
  }

  return (
    <div className="p-4 lg:p-6">
      <PageHeader title="Audit Log" subtitle="Every sign-in, acknowledgement and configuration change, with who did it and from where" icon={<ScrollText size={20} />}
        actions={<>
          <Button variant="outline" size="sm" onClick={reload}><RefreshCw size={14} className={loading ? "animate-spin" : ""} /> Refresh</Button>
          <Button variant="outline" size="sm" onClick={exportCsv} disabled={!shown.length}><Download size={14} /> Export CSV</Button>
        </>} />
      {failedLogins > 0 && <div className="mb-4 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-2.5 text-sm text-red-200">{failedLogins} failed sign-in attempt{failedLogins > 1 ? "s" : ""} in this view.</div>}
      <Card className="mb-4 flex flex-wrap items-end gap-3 p-3">
        <Field label="Action" className="w-40"><Select value={f.action} onChange={(e) => setF({ ...f, action: e.target.value })}>{GROUPS.map((g) => <option key={g} value={g}>{g ? g : "All actions"}</option>)}</Select></Field>
        <Field label="User" className="w-40"><Select value={f.user} onChange={(e) => setF({ ...f, user: e.target.value })}><option value="">All users</option>{users.map((u) => <option key={u}>{u}</option>)}</Select></Field>
        <Field label="Since" className="w-52"><Input type="datetime-local" value={f.since} onChange={(e) => setF({ ...f, since: e.target.value })} /></Field>
        <div className="relative min-w-48 flex-1"><Search size={15} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" aria-hidden /><Input aria-label="Search audit log" className="pl-9" placeholder="Search path, IP, detail…" value={f.q} onChange={(e) => setF({ ...f, q: e.target.value })} /></div>
      </Card>
      {error ? <ErrorState message={error} onRetry={reload} /> : !loading && !shown.length ? (
        <EmptyState icon={<ScrollText size={22} />} title="No audit entries">Actions appear here as soon as anyone signs in or changes something.</EmptyState>
      ) : (
        <Table>
          <thead><tr><th>Time</th><th>User</th><th>Action</th><th className="hidden md:table-cell">Request</th><th>Result</th><th className="hidden lg:table-cell">IP</th></tr></thead>
          <tbody>
            {shown.map((r) => (
              <tr key={r.id}>
                <td className="whitespace-nowrap font-mono text-xs text-slate-400">{fmtTs(r.ts)}</td>
                <td className="text-slate-200">{r.username ?? <span className="text-slate-500">anonymous</span>}</td>
                <td><Badge tone={tone(r.action) as "slate"}>{r.action}</Badge>{r.detail && <span className="ml-2 text-xs text-slate-500">{r.detail}</span>}</td>
                <td className="hidden max-w-xs truncate font-mono text-xs text-slate-500 md:table-cell">{r.method} {r.path}</td>
                <td><span className={cn("font-mono text-xs", r.status >= 400 ? "text-red-300" : "text-emerald-300")}>{r.status}</span></td>
                <td className="hidden font-mono text-xs text-slate-500 lg:table-cell">{r.ip ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </Table>
      )}
    </div>
  );
}
