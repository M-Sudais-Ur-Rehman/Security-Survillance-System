// Printable incident report (opened in a new tab from an alert; the browser's "Save as PDF" makes the PDF).
import { useEffect } from "react";
import { useParams } from "react-router-dom";
import { Printer, ShieldHalf } from "lucide-react";
import { authUrl, fmtTs, IncidentReport, DISPOSITIONS } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { useApi } from "@/lib/hooks";
import { sevStyle, titleCase } from "@/lib/utils";

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return <tr className="border-b border-slate-200"><th className="w-44 py-1.5 pr-4 text-left align-top text-xs font-semibold uppercase tracking-wide text-slate-500">{k}</th><td className="py-1.5 text-sm text-slate-900">{v}</td></tr>;
}

export default function IncidentReportPage() {
  const { id } = useParams();
  const { user } = useAuth();
  const { data, error } = useApi<IncidentReport>(`/api/reports/incident/${id}`);
  useEffect(() => { document.title = `Incident #${id} · Sentinel`; }, [id]);
  if (error) return <div className="p-10 text-red-600">Could not load incident #{id}: {error}</div>;
  if (!data) return <div className="p-10 text-slate-500">Loading incident #{id}…</div>;
  const e = data.event;
  const ref = `INC-${new Date(e.ts).getFullYear()}-${String(e.id).padStart(6, "0")}`;
  return (
    <div className="min-h-screen bg-slate-100 py-8 print:bg-white print:py-0">
      <div className="mx-auto mb-4 flex max-w-[210mm] justify-end gap-2 print:hidden">
        <button onClick={() => window.print()} className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-700"><Printer size={15} /> Print / Save as PDF</button>
      </div>
      <article className="mx-auto max-w-[210mm] bg-white p-10 text-slate-900 shadow-xl print:max-w-none print:p-0 print:shadow-none">
        <header className="flex items-start justify-between border-b-2 border-slate-900 pb-4">
          <div className="flex items-center gap-3">
            <div className="grid h-10 w-10 place-items-center rounded-lg bg-slate-900 text-cyan-300"><ShieldHalf size={22} /></div>
            <div><div className="text-lg font-bold tracking-wide">SENTINEL</div><div className="text-[10px] uppercase tracking-[.25em] text-slate-500">Incident report</div></div>
          </div>
          <div className="text-right text-xs text-slate-600">
            <div className="font-mono text-base font-semibold text-slate-900">{ref}</div>
            <div>Generated {new Date().toLocaleString()}</div><div>by {user?.username}</div>
          </div>
        </header>
        <h1 className="mt-6 text-2xl font-semibold">{titleCase(e.type)}{e.data?.name ? ` · ${e.data.name}` : ""}</h1>
        <div className="mt-1 flex items-center gap-2 text-sm">
          <span className="rounded px-2 py-0.5 text-xs font-bold uppercase text-white" style={{ background: sevStyle(e.severity).hex }}>{e.severity}</span>
          <span className="text-slate-600">{e.alert ? titleCase(data.case?.status ?? (e.acknowledged_at ? "acknowledged" : "open alert")) : "Event"}{data.case?.disposition ? ` · ${DISPOSITIONS.find((d) => d.value === data.case!.disposition)?.label}` : ""}</span>
        </div>

        <section className="mt-6 grid grid-cols-[1fr_auto] gap-6">
          <table className="w-full"><tbody>
            <Row k="Date & time" v={fmtTs(e.ts)} />
            <Row k="Device / location" v={`${data.device?.name ?? "—"}${e.lat != null ? ` · ${e.lat.toFixed(5)}, ${e.lon?.toFixed(5)}` : ""}`} />
            <Row k="Category" v={titleCase(e.category)} />
            <Row k="Detection" v={`${titleCase(e.type)}${e.confidence != null ? ` (${Math.round(e.confidence * 100)}% confidence)` : ""}`} />
            <Row k="Tracked subject" v={e.track_id != null ? `Track #${e.track_id}` : "—"} />
            <Row k="Identified person" v={data.person ? `${data.person.name} (${data.person.category})` : "Not identified"} />
            <Row k="Acknowledged" v={e.acknowledged_at ? `${fmtTs(e.acknowledged_at)} by ${data.acknowledged_by ?? "unknown"}` : "Not acknowledged"} />
            {e.alert && <Row k="Assigned to" v={data.case?.assignee ?? "Unassigned"} />}
            {data.case?.resolved_at && <Row k="Resolved" v={`${fmtTs(data.case.resolved_at)} · ${DISPOSITIONS.find((d) => d.value === data.case!.disposition)?.label ?? "closed"}`} />}
            <Row k="Operator review" v={e.data?.feedback ? (e.data.feedback.correct ? "Confirmed correct" : `Corrected to "${titleCase(e.data.feedback.label ?? "")}"`) : "Not reviewed"} />
            <Row k="Video evidence" v={data.recording ? `Recording #${data.recording.id}, ${fmtTs(data.recording.started_at)}, ${data.recording.frames} frames` : "None"} />
          </tbody></table>
          {e.snapshot_path && <img src={authUrl(`/api/events/${e.id}/snapshot`)} alt="Snapshot at time of detection" className="w-64 rounded border border-slate-300 object-cover" onError={(x) => ((x.target as HTMLImageElement).style.display = "none")} />}
        </section>

        <section className="mt-8 break-inside-avoid">
          <h2 className="mb-2 text-sm font-bold uppercase tracking-wider text-slate-700">Related activity on this device (±2 min)</h2>
          {data.related.length === 0 ? <p className="text-sm text-slate-500">None.</p> : (
            <table className="w-full text-sm"><thead><tr className="border-b-2 border-slate-300 text-left text-xs uppercase text-slate-500"><th className="py-1">Time</th><th>Category</th><th>Type</th><th>Severity</th><th>Alert</th></tr></thead>
              <tbody>{data.related.map((r) => <tr key={r.id} className="border-b border-slate-200"><td className="py-1 font-mono text-xs">{fmtTs(r.ts)}</td><td>{titleCase(r.category)}</td><td>{titleCase(r.type)}</td><td>{r.severity}</td><td>{r.alert ? "yes" : ""}</td></tr>)}</tbody></table>
          )}
        </section>

        <section className="mt-8 break-inside-avoid">
          <h2 className="mb-2 text-sm font-bold uppercase tracking-wider text-slate-700">Handling history</h2>
          <ul className="text-sm">
            <li className="border-b border-slate-200 py-1"><span className="font-mono text-xs">{fmtTs(e.ts)}</span> · detected automatically</li>
            {(data.case?.activity?.length ? data.case.activity.map((a, i) => (
              <li key={i} className="border-b border-slate-200 py-1"><span className="font-mono text-xs">{fmtTs(a.ts)}</span> · <b>{a.username ?? "system"}</b> {a.kind === "escalate" ? `escalated ${a.data.from} → ${a.data.to}` : a.kind === "assign" ? (a.data.assignee ? `assigned to ${a.data.assignee}` : "unassigned") : a.kind === "resolve" ? `resolved (${DISPOSITIONS.find((d) => d.value === a.data.disposition)?.label ?? "closed"})` : a.kind === "note" ? "note" : a.kind === "ack" ? "acknowledged" : a.kind}
                {a.text && !["ack"].includes(a.kind) && !(a.kind === "assign" && a.text.startsWith("Assigned to")) && a.text !== "Reopened" && <div className="mt-0.5 whitespace-pre-wrap pl-4 text-slate-700">“{a.text}”</div>}</li>
            )) : data.history.map((h, i) => <li key={i} className="border-b border-slate-200 py-1"><span className="font-mono text-xs">{fmtTs(h.ts)}</span> · {h.action.replace("event.", "")} by {h.username ?? "unknown"}</li>))}
          </ul>
        </section>

        <section className="mt-10 grid grid-cols-2 gap-10 break-inside-avoid text-sm">
          <div><div className="mb-8 text-xs font-semibold uppercase tracking-wide text-slate-500">Notes</div><div className="h-20 border-b border-slate-400" /></div>
          <div><div className="mb-8 text-xs font-semibold uppercase tracking-wide text-slate-500">Reviewed by (name, signature, date)</div><div className="h-20 border-b border-slate-400" /></div>
        </section>
        <footer className="mt-10 border-t border-slate-300 pt-2 text-center text-[10px] text-slate-500">Confidential: generated by the Sentinel on-premise security system. Event #{e.id}.</footer>
      </article>
    </div>
  );
}
