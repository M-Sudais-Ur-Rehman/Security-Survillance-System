import { FormEvent, useEffect, useState } from "react";
import { api, Device, fmtTs, getToken, ServerInfo } from "../lib/api";
import { useAuth } from "../lib/auth";
import { useLive } from "../lib/live";
import PrivacyEditor from "../components/PrivacyEditor";

const KIND_LABEL: Record<string, string> = { phone: "Phone", usb: "USB webcam", rtsp: "RTSP / IP camera", http: "HTTP / MJPEG stream", file: "Video file" };
const SOURCE_HINT: Record<string, string> = {
  usb: "0 (first webcam), 1, ...",
  rtsp: "rtsp://user:pass@192.168.1.64:554/Streaming/Channels/101",
  http: "http://192.168.1.30:8080/video  (e.g. IP Webcam app)",
  file: "C:/clips/demo.mp4",
};

function QrCode({ id }: { id: number }) {
  const [svg, setSvg] = useState("");
  useEffect(() => {
    fetch(`/api/devices/${id}/qr.svg`, { headers: { Authorization: `Bearer ${getToken()}` } })
      .then((r) => (r.ok ? r.text() : "")).then(setSvg).catch(() => setSvg(""));
  }, [id]);
  return svg ? <div className="qr" dangerouslySetInnerHTML={{ __html: svg }} /> : null;
}

export default function DevicesPage() {
  const { user } = useAuth();
  const { online, health } = useLive();
  const [devices, setDevices] = useState<Device[]>([]);
  const [info, setInfo] = useState<ServerInfo | null>(null);
  const [form, setForm] = useState({ name: "", kind: "phone", source: "" });
  const [test, setTest] = useState<{ ok: boolean; error?: string; width?: number; height?: number; fps?: number; preview?: string } | null>(null);
  const [qrFor, setQrFor] = useState<number | null>(null);
  const [privacyFor, setPrivacyFor] = useState<Device | null>(null);
  const [err, setErr] = useState("");
  const isAdmin = user?.role === "admin";
  const load = () => api<Device[]>("/api/devices").then(setDevices);
  useEffect(() => { load(); }, [online.size]);
  useEffect(() => { api<ServerInfo>("/api/server-info").then(setInfo).catch(() => {}); }, []);

  async function add(e: FormEvent) {
    e.preventDefault(); setErr("");
    try {
      await api("/api/devices", { method: "POST", body: JSON.stringify({ name: form.name, kind: form.kind, source: form.kind === "phone" ? null : form.source }) });
      setForm({ name: "", kind: form.kind, source: "" }); setTest(null); load();
    } catch (ex) { setErr(String((ex as Error).message)); }
  }
  async function testSource() {
    setTest({ ok: false, error: "testing..." });
    setTest(await api("/api/devices/test-source", { method: "POST", body: JSON.stringify({ source: form.source, kind: form.kind }) }));
  }
  async function probeUsb() {
    const cams = await api<{ index: number; width: number; height: number }[]>("/api/devices/probe-usb");
    setErr(cams.length ? `USB cameras found: ${cams.map((c) => `${c.index} (${c.width}x${c.height})`).join(", ")}` : "No USB camera found on the server");
  }
  const base = info?.phone_base_url || `https://${location.hostname}:8000`;
  const url = (d: Device) => `${base}/sensor/?token=${d.token}`;

  return (
    <div className="page">
      <h2>Cameras and sensor devices</h2>
      {info && <p className="muted">Phones connect to <code>{info.phone_base_url}</code> (LAN: {info.lan_ips.join(", ") || "none found"}). Scan a phone's QR code below with its camera.</p>}
      {isAdmin && (
        <form className="card row-form" onSubmit={add}>
          <input placeholder="Name, e.g. Gate camera" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} required />
          <select value={form.kind} onChange={(e) => { setForm({ ...form, kind: e.target.value }); setTest(null); }}>
            {Object.entries(KIND_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
          {form.kind !== "phone" && (
            <>
              <input placeholder={SOURCE_HINT[form.kind]} value={form.source} onChange={(e) => setForm({ ...form, source: e.target.value })} required style={{ minWidth: 320 }} />
              <button type="button" onClick={testSource} disabled={!form.source}>Test</button>
              {form.kind === "usb" && <button type="button" onClick={probeUsb}>Find USB cameras</button>}
            </>
          )}
          <button>Add</button>
        </form>
      )}
      {err && <p className="muted">{err}</p>}
      {privacyFor && <PrivacyEditor device={privacyFor} onClose={() => { setPrivacyFor(null); load(); }} />}
      {test && (
        <div className="card">
          {test.ok ? <>Source works: {test.width}x{test.height} @ {test.fps || "?"} fps {test.preview && <img className="preview" src={test.preview} />}</> : <>Test failed: {test.error}</>}
        </div>
      )}
      <table>
        <thead><tr><th>Name</th><th>Type</th><th>Status</th><th>Stream</th><th>Last seen</th><th>Source / phone link</th><th></th></tr></thead>
        <tbody>
          {devices.map((d) => {
            const h = health[d.id];
            const state = h?.state || d.state || (online.has(d.id) ? "ok" : "offline");
            return (
              <tr key={d.id}>
                <td>{d.name}</td>
                <td>{KIND_LABEL[d.kind || "phone"]}</td>
                <td><span className={`health ${state}`} title={h?.last_error || ""}>{state}</span>{h?.problems?.length ? <span className="muted"> {h.problems.join(", ")}</span> : null}</td>
                <td className="muted">{h && state !== "offline" ? `${h.width}x${h.height} · ${h.fps_in} fps · ${h.latency_ms ?? "-"} ms · ${h.reconnects} reconnects` : "-"}</td>
                <td>{d.last_seen ? fmtTs(d.last_seen) : d.kind === "phone" ? "never" : "-"}</td>
                <td>
                  {d.kind === "phone" || !d.kind ? (
                    <>
                      <code>{url(d)}</code> <button className="link" onClick={() => navigator.clipboard.writeText(url(d))}>copy</button>
                      {isAdmin && <button className="link" onClick={() => setQrFor(qrFor === d.id ? null : d.id)}>QR</button>}
                      {qrFor === d.id && <QrCode id={d.id} />}
                    </>
                  ) : <code>{d.source}</code>}
                </td>
                <td>
                  {user?.role !== "viewer" && <button className="link" onClick={() => api(`/api/devices/${d.id}/restart`, { method: "POST" }).then(load).catch((e) => setErr(e.message))}>Restart</button>}
                  {isAdmin && d.kind !== "phone" && <button className="link" onClick={() => api(`/api/devices/${d.id}`, { method: "PATCH", body: JSON.stringify({ enabled: !d.enabled }) }).then(load)}>{d.enabled ? "Disable" : "Enable"}</button>}
                  {isAdmin && <button className="link" onClick={() => setPrivacyFor(d)}>Privacy{d.privacy_masks?.length || (d.blur_faces && d.blur_faces !== "off") ? " ✓" : ""}</button>}
                  {isAdmin && <button className="link" onClick={() => api(`/api/devices/${d.id}`, { method: "DELETE" }).then(load)}>Delete</button>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
