// Alert rules decide which detections become alerts (specific person, specific action, anomaly, interaction, zone).
import { FormEvent, useEffect, useState } from "react";
import { api, Device, Geofence, Person, Rule } from "../lib/api";
import { canOperate, useAuth } from "../lib/auth";

const TARGETS: Record<string, string[]> = {
  action: ["*", "falling", "lying", "running", "hands_up", "punching", "sitting"],
  anomaly: ["*", "fall", "loitering", "running", "crowd"],
  interaction: ["*", "interaction", "approach", "fight"],
  geofence: ["*", "breach"],
};

export default function RulesPage() {
  const { user } = useAuth();
  const [rules, setRules] = useState<Rule[]>([]);
  const [persons, setPersons] = useState<Person[]>([]);
  const [devices, setDevices] = useState<Device[]>([]);
  const [fences, setFences] = useState<Geofence[]>([]);
  const [form, setForm] = useState({ name: "", kind: "action", target: "*", device_id: "", severity: "medium", record_clip: true });
  const [fence, setFence] = useState({ name: "", polygon: "", mode: "outside" });

  const load = () => {
    api<Rule[]>("/api/rules").then(setRules);
    api<Geofence[]>("/api/geofences").then(setFences);
  };
  useEffect(() => { load(); api<Person[]>("/api/persons").then(setPersons); api<Device[]>("/api/devices").then(setDevices); }, []);

  async function addRule(e: FormEvent) {
    e.preventDefault();
    await api("/api/rules", { method: "POST", body: JSON.stringify({ ...form, device_id: form.device_id ? Number(form.device_id) : null }) });
    load();
  }
  async function addFence(e: FormEvent) {
    e.preventDefault();
    // "lat,lon; lat,lon; ..." -> [[lat, lon], ...]
    const polygon = fence.polygon.split(";").map((p) => p.split(",").map(Number)).filter((p) => p.length === 2);
    await api("/api/geofences", { method: "POST", body: JSON.stringify({ ...fence, polygon }) });
    setFence({ name: "", polygon: "", mode: "outside" });
    load();
  }

  const targets = form.kind === "person" ? [["*", "any enrolled person"], ...persons.map((p) => [String(p.id), p.name])]
    : (TARGETS[form.kind] || ["*"]).map((t) => [t, t]);

  return (
    <div className="page">
      <h2>Alert rules</h2>
      {canOperate(user) && (
        <form className="card row-form" onSubmit={addRule}>
          <input placeholder="Rule name" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} required />
          <select value={form.kind} onChange={(e) => setForm({ ...form, kind: e.target.value, target: "*" })}>
            {["person", "action", "anomaly", "interaction", "geofence"].map((k) => <option key={k}>{k}</option>)}
          </select>
          <select value={form.target} onChange={(e) => setForm({ ...form, target: e.target.value })}>
            {targets.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
          </select>
          <select value={form.device_id} onChange={(e) => setForm({ ...form, device_id: e.target.value })}>
            <option value="">all devices</option>
            {devices.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select>
          <select value={form.severity} onChange={(e) => setForm({ ...form, severity: e.target.value })}>
            {["low", "medium", "high", "critical"].map((s) => <option key={s}>{s}</option>)}
          </select>
          <label><input type="checkbox" checked={form.record_clip} onChange={(e) => setForm({ ...form, record_clip: e.target.checked })} /> record clip</label>
          <button>Add rule</button>
        </form>
      )}
      <table>
        <thead><tr><th>Name</th><th>Kind</th><th>Target</th><th>Device</th><th>Severity</th><th>Clip</th><th></th></tr></thead>
        <tbody>
          {rules.map((r) => (
            <tr key={r.id}>
              <td>{r.name}</td><td>{r.kind}</td>
              <td>{r.kind === "person" && r.target !== "*" ? persons.find((p) => String(p.id) === r.target)?.name : r.target}</td>
              <td>{r.device_id ?? "all"}</td><td>{r.severity}</td><td>{r.record_clip ? "yes" : "no"}</td>
              <td>{canOperate(user) && <button className="link" onClick={() => api(`/api/rules/${r.id}`, { method: "DELETE" }).then(load)}>Delete</button>}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted">Built-in alerts even without rules: fall (camera or IMU), fight, enrolled face match, geofence breach.</p>

      <h2>Geofences</h2>
      {canOperate(user) && (
        <form className="card row-form" onSubmit={addFence}>
          <input placeholder="Zone name" value={fence.name} onChange={(e) => setFence({ ...fence, name: e.target.value })} required />
          <input style={{ flex: 2 }} placeholder="lat,lon; lat,lon; lat,lon; ..." value={fence.polygon} onChange={(e) => setFence({ ...fence, polygon: e.target.value })} required />
          <select value={fence.mode} onChange={(e) => setFence({ ...fence, mode: e.target.value })}>
            <option value="outside">alert when device leaves</option><option value="inside">alert when device enters</option>
          </select>
          <button>Add zone</button>
        </form>
      )}
      <ul>
        {fences.map((f) => (
          <li key={f.id}>{f.name} ({f.polygon.length} points, alert when {f.mode}){" "}
            {canOperate(user) && <button className="link" onClick={() => api(`/api/geofences/${f.id}`, { method: "DELETE" }).then(load)}>Delete</button>}
          </li>
        ))}
      </ul>
    </div>
  );
}
