import { FormEvent, useEffect, useState } from "react";
import { api, Device, fmtTs } from "../lib/api";
import { useAuth } from "../lib/auth";
import { useLive } from "../lib/live";

export default function DevicesPage() {
  const { user } = useAuth();
  const { online } = useLive();
  const [devices, setDevices] = useState<Device[]>([]);
  const [name, setName] = useState("");
  const [host, setHost] = useState(localStorage.getItem("sensorHost") || `${location.hostname}:8000`);
  const load = () => api<Device[]>("/api/devices").then(setDevices);
  useEffect(() => { load(); }, [online.size]);

  async function add(e: FormEvent) {
    e.preventDefault();
    await api("/api/devices", { method: "POST", body: JSON.stringify({ name }) });
    setName(""); load();
  }
  const url = (d: Device) => `https://${host}/sensor/?token=${d.token}`;

  return (
    <div className="page">
      <h2>Sensor devices (phones)</h2>
      <div className="card row-form">
        <label>Laptop address the phones use (LAN IP:port)
          <input value={host} onChange={(e) => { setHost(e.target.value); localStorage.setItem("sensorHost", e.target.value); }} />
        </label>
      </div>
      {user?.role === "admin" && (
        <form className="card row-form" onSubmit={add}>
          <input placeholder="Device name, e.g. Gate phone" value={name} onChange={(e) => setName(e.target.value)} required />
          <button>Register device</button>
        </form>
      )}
      <table>
        <thead><tr><th>Name</th><th>Status</th><th>Last seen</th><th>Sensor link (open on the phone)</th><th></th></tr></thead>
        <tbody>
          {devices.map((d) => (
            <tr key={d.id}>
              <td>{d.name}</td>
              <td><span className={`dot ${online.has(d.id) ? "ok" : "bad"}`} /> {online.has(d.id) ? "online" : "offline"}</td>
              <td>{d.last_seen ? fmtTs(d.last_seen) : "never"}</td>
              <td><code>{url(d)}</code> <button className="link" onClick={() => navigator.clipboard.writeText(url(d))}>copy</button></td>
              <td>{user?.role === "admin" && <button className="link" onClick={() => api(`/api/devices/${d.id}`, { method: "DELETE" }).then(load)}>Delete</button>}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
