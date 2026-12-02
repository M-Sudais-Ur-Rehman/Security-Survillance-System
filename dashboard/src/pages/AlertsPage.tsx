import { useEffect, useState } from "react";
import { sevClass } from "../components/EventFeed";
import FeedbackBox from "../components/FeedbackBox";
import { api, authUrl, EventRow, fmtTs } from "../lib/api";
import { canOperate, useAuth } from "../lib/auth";
import { useLive } from "../lib/live";

const CATEGORIES = ["", "person", "action", "anomaly", "interaction", "imu", "geofence"];

export default function AlertsPage() {
  const { user } = useAuth();
  const liveCount = useLive().events.length;
  const [rows, setRows] = useState<EventRow[]>([]);
  const [filter, setFilter] = useState({ category: "", type: "", alertsOnly: true, unacked: false, since: "", review: false });
  const [selected, setSelected] = useState<EventRow | null>(null);

  function load() {
    const q = new URLSearchParams();
    if (filter.category) q.set("category", filter.category);
    if (filter.type) q.set("type", filter.type);
    if (filter.alertsOnly) q.set("alert", "true");
    if (filter.unacked) q.set("unacknowledged", "true");
    if (filter.since) q.set("since", new Date(filter.since).toISOString());
    if (filter.review) q.set("reviewable", "true");
    api<EventRow[]>(`/api/events?${q}`).then(setRows);
  }
  useEffect(load, [filter, liveCount]);

  async function ack(id: number) { await api(`/api/events/${id}/ack`, { method: "POST" }); load(); }

  return (
    <div className="page">
      <h2>Alerts & events</h2>
      <div className="filters">
        <select value={filter.category} onChange={(e) => setFilter({ ...filter, category: e.target.value })}>
          {CATEGORIES.map((c) => <option key={c} value={c}>{c || "all categories"}</option>)}
        </select>
        <input placeholder="type (fall, face_match, fight...)" value={filter.type} onChange={(e) => setFilter({ ...filter, type: e.target.value })} />
        <input type="datetime-local" value={filter.since} onChange={(e) => setFilter({ ...filter, since: e.target.value })} />
        <label><input type="checkbox" checked={filter.alertsOnly} onChange={(e) => setFilter({ ...filter, alertsOnly: e.target.checked })} /> alerts only</label>
        <label><input type="checkbox" checked={filter.unacked} onChange={(e) => setFilter({ ...filter, unacked: e.target.checked })} /> unacknowledged</label>
        <label title="Action / interaction events not yet confirmed or corrected"><input type="checkbox" checked={filter.review} onChange={(e) => setFilter({ ...filter, review: e.target.checked, alertsOnly: e.target.checked ? false : filter.alertsOnly })} /> needs review</label>
      </div>
      <div className="split">
        <table>
          <thead><tr><th>Time</th><th>Device</th><th>Category</th><th>Type</th><th>Severity</th><th>Track</th><th></th></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id} onClick={() => setSelected(r)} className={selected?.id === r.id ? "sel" : ""}>
                <td>{fmtTs(r.ts)}</td><td>{r.device_id}</td><td>{r.category}</td><td>{r.type}{r.data.feedback ? <span className="muted"> → {(r.data.feedback as { label: string }).label}</span> : null}</td>
                <td><span className={sevClass(r.severity)}>{r.severity}</span></td><td>{r.track_id ?? "-"}</td>
                <td>{r.alert && !r.acknowledged_at && canOperate(user) && <button onClick={(e) => { e.stopPropagation(); ack(r.id); }}>Ack</button>}
                  {r.acknowledged_at && <span className="muted">acked</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {selected && (
          <div className="card detail">
            <h3>{selected.category}: {selected.type}{selected.confidence != null && <span className="muted"> {Math.round(selected.confidence * 100)}%</span>}</h3>
            <FeedbackBox event={selected} onSaved={(e) => { setSelected(e); setRows((rs) => rs.map((r) => (r.id === e.id ? e : r))); }} />
            <div className="muted">{fmtTs(selected.ts)} · device {selected.device_id}</div>
            {selected.snapshot_path && <img src={authUrl(`/api/events/${selected.id}/snapshot`)} />}
            {selected.recording_id && <video controls src={authUrl(`/api/recordings/${selected.recording_id}/video`)} />}
            <pre>{JSON.stringify(selected.data, null, 2)}</pre>
          </div>
        )}
      </div>
    </div>
  );
}
