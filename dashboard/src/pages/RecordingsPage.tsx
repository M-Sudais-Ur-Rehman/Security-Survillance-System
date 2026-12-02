import { useEffect, useState } from "react";
import { api, authUrl, Device, fmtTs, Recording } from "../lib/api";

export default function RecordingsPage() {
  const [rows, setRows] = useState<Recording[]>([]);
  const [devices, setDevices] = useState<Device[]>([]);
  const [deviceId, setDeviceId] = useState("");
  const [trigger, setTrigger] = useState("");
  const [playing, setPlaying] = useState<Recording | null>(null);

  useEffect(() => { api<Device[]>("/api/devices").then(setDevices); }, []);
  useEffect(() => {
    const q = new URLSearchParams();
    if (deviceId) q.set("device_id", deviceId);
    if (trigger) q.set("trigger", trigger);
    api<Recording[]>(`/api/recordings?${q}`).then(setRows);
  }, [deviceId, trigger]);
  const name = (id: number) => devices.find((d) => d.id === id)?.name ?? `#${id}`;

  return (
    <div className="page">
      <h2>Recordings</h2>
      <div className="filters">
        <select value={deviceId} onChange={(e) => setDeviceId(e.target.value)}>
          <option value="">all devices</option>
          {devices.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
        </select>
        <select value={trigger} onChange={(e) => setTrigger(e.target.value)}>
          <option value="">all</option><option value="event">event clips</option><option value="manual">manual</option>
        </select>
      </div>
      <div className="split">
        <table>
          <thead><tr><th>Started</th><th>Device</th><th>Trigger</th><th>Frames</th><th>Duration</th></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id} onClick={() => setPlaying(r)} className={playing?.id === r.id ? "sel" : ""}>
                <td>{fmtTs(r.started_at)}</td><td>{name(r.device_id)}</td><td>{r.trigger}</td><td>{r.frames}</td>
                <td>{r.ended_at ? `${Math.round((+new Date(r.ended_at) - +new Date(r.started_at)) / 1000)} s` : "recording..."}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {playing && (
          <div className="card detail">
            <h3>{name(playing.device_id)} · {fmtTs(playing.started_at)}</h3>
            <video key={playing.id} controls autoPlay src={authUrl(`/api/recordings/${playing.id}/video`)} />
          </div>
        )}
      </div>
    </div>
  );
}
