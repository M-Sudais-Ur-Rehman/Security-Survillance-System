import { Link } from "react-router-dom";
import { FormEvent, useState } from "react";
import { QRCodeSVG } from "qrcode.react";
import { Camera, CheckCircle2, EyeOff, Copy, ExternalLink, MonitorSmartphone, Plus, QrCode, RotateCcw, ScanSearch, SlidersHorizontal, Smartphone, Trash2, TriangleAlert, Usb, Video, Webcam, XCircle } from "lucide-react";
import { toast } from "sonner";
import { api, ApiError, del, Device, patch, post, timeAgo } from "@/lib/api";
import { isAdmin, useAuth } from "@/lib/auth";
import { useServerInfo, useTick, highlightCls, useHighlight } from "@/lib/hooks";
import { useLive, useLiveStore } from "@/lib/live";
import { setPrefs, usePrefs } from "@/lib/prefs";
import { cn, deviceColor, titleCase } from "@/lib/utils";
import PrivacyEditor from "@/components/PrivacyEditor";
import { Badge, Button, Card, EmptyState, Field, Input, Modal, PageHeader, Select, StatusDot, Switch } from "@/components/ui";

type Dev = Device & { kind?: string; source?: string | null; role?: string; enabled?: boolean; state?: string };
interface SourceTest { ok: boolean; width?: number; height?: number; fps?: number; error?: string; preview?: string }
const NOT_YET = "This needs the camera-reliability update on the server";
const missing = (e: unknown) => [404, 405].includes((e as ApiError).status);
const TEST_HINT: Record<string, string> = {
  rtsp: "Check the IP address, port, user name and password, and that the server is on the same network. Tip: the same URL should play in VLC (Media > Open Network Stream).",
  http: "Open the URL in a browser on the server PC: it should show the video or a JPEG.",
  usb: "Check the camera is plugged into the server PC and not in use by another app. Use Detect to list cameras.",
  file: "The path is on the server PC, not this browser. Check it exists and is a video OpenCV can read (mp4, avi, mkv).",
};
const KINDS = [
  { value: "phone", label: "Phone (browser)", icon: Smartphone, help: "Camera + GPS + motion sensors from a phone. Pair by scanning the QR code." },
  { value: "rtsp", label: "IP camera (RTSP)", icon: Video, help: "rtsp://user:pass@192.168.1.50:554/stream1" },
  { value: "http", label: "HTTP / MJPEG", icon: Camera, help: "http://192.168.1.60:8080/video" },
  { value: "usb", label: "USB webcam", icon: Usb, help: "Camera index on the server, e.g. 0" },
  { value: "file", label: "Video file", icon: Webcam, help: "Path to a video on the server (demo / testing)" },
];

function PairModal({ d, onClose }: { d: Dev | null; onClose: () => void }) {
  const { sensorUrl, needsHost, host } = useServerInfo();
  if (!d) return null;
  const url = sensorUrl(d.token);
  return (
    <Modal open={!!d} onClose={onClose} title={`Pair "${d.name}"`}>
      <div className="flex flex-col items-center gap-4 text-center">
        {needsHost ? (
          <div className="flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-left text-sm text-amber-200">
            <TriangleAlert size={16} className="mt-0.5 shrink-0" />
            <div>The server's LAN address is unknown because you opened the dashboard via localhost. Enter the laptop's Wi-Fi IP below (run <code>ipconfig</code>) so the phone can reach it.</div>
          </div>
        ) : (
          <div className="rounded-2xl bg-white p-4"><QRCodeSVG value={url} size={220} level="M" /></div>
        )}
        <div className="w-full">
          <Field label="Server address phones use (LAN IP:port)">
            <Input defaultValue={host ?? ""} placeholder="192.168.1.20:8000" onBlur={(e) => setPrefs({ sensorHost: e.target.value.trim() })} />
          </Field>
        </div>
        <div className="flex w-full items-start gap-2 rounded-lg border border-line bg-bg-soft px-3 py-2">
          {/* the whole link, wrapped: a cut-off link can't be typed into a phone */}
          <code className="min-w-0 flex-1 select-all break-all text-left text-xs leading-relaxed text-slate-300">{url}</code>
          <button aria-label="Copy link" onClick={() => { navigator.clipboard?.writeText(url); toast.success("Link copied"); }} className="text-slate-400 hover:text-brand"><Copy size={15} /></button>
        </div>
        <ol className="w-full list-decimal space-y-1 pl-5 text-left text-sm text-slate-400">
          <li>Connect the phone to the same Wi-Fi as this server.</li>
          <li>Scan the QR code with the phone camera and open the link.</li>
          <li>Accept the certificate warning (self-signed HTTPS), then allow camera, location and motion access.</li>
          <li>Tap Start. The device turns green here within a few seconds.</li>
        </ol>
      </div>
    </Modal>
  );
}

function StreamModal({ d, onClose }: { d: Dev | null; onClose: () => void }) {
  const [cfg, setCfg] = useState({ auto: true, fps: 8, width: 640, quality: 0.6 });
  const [busy, setBusy] = useState(false);
  if (!d) return null;
  async function apply() {
    setBusy(true);
    try { await post(`/api/devices/${d!.id}/stream-config`, cfg.auto ? { auto: true } : cfg); toast.success(cfg.auto ? "Automatic quality restored" : "Stream settings sent to the phone"); onClose(); }
    catch (e) { toast.error(missing(e) ? NOT_YET : (e as Error).message); } finally { setBusy(false); }
  }
  return (
    <Modal open onClose={onClose} title={`Stream quality · ${d.name}`} footer={<><Button variant="ghost" onClick={onClose}>Cancel</Button><Button variant="primary" onClick={apply} loading={busy}>Apply</Button></>}>
      <div className="space-y-4">
        <Switch checked={cfg.auto} onChange={(v) => setCfg({ ...cfg, auto: v })} label="Automatic (adapts to Wi-Fi and server load)" />
        <div className={cfg.auto ? "pointer-events-none grid grid-cols-3 gap-3 opacity-40" : "grid grid-cols-3 gap-3"}>
          <Field label="Frame rate"><Select value={cfg.fps} onChange={(e) => setCfg({ ...cfg, fps: +e.target.value })}>{[2, 4, 6, 8, 10, 12, 15].map((v) => <option key={v} value={v}>{v} fps</option>)}</Select></Field>
          <Field label="Resolution"><Select value={cfg.width} onChange={(e) => setCfg({ ...cfg, width: +e.target.value })}>{[320, 480, 640, 960, 1280].map((v) => <option key={v} value={v}>{v} px wide</option>)}</Select></Field>
          <Field label="JPEG quality"><Select value={cfg.quality} onChange={(e) => setCfg({ ...cfg, quality: +e.target.value })}>{[0.4, 0.5, 0.6, 0.7, 0.8, 0.9].map((v) => <option key={v} value={v}>{Math.round(v * 100)}%</option>)}</Select></Field>
        </div>
        <p className="text-xs text-slate-500">Higher settings improve recognition at distance but use more Wi-Fi and server CPU/GPU.</p>
      </div>
    </Modal>
  );
}

export default function DevicesPage() {
  const focusId = useHighlight();
  useTick(15000);
  const { user } = useAuth();
  const store = useLiveStore();
  const devices = useLive((s) => s.devices) as Dev[];
  const online = useLive((s) => s.online);
  const health = useLive((s) => s.health);
  const frameStats = useLive((s) => s.frameStats);
  const imu = useLive((s) => s.imu);
  const gps = useLive((s) => s.gps);
  const wearable = useLive((s) => s.wearable);
  const { needsHost } = useServerInfo();
  const [prefs] = usePrefs();
  const [adding, setAdding] = useState(false);
  const [pair, setPair] = useState<Dev | null>(null);
  const [form, setForm] = useState({ name: "", kind: "phone", source: "" });
  const [busy, setBusy] = useState(false);
  const [stream, setStream] = useState<Dev | null>(null);
  const [privacy, setPrivacy] = useState<Dev | null>(null);
  const [test, setTest] = useState<SourceTest | null>(null);
  const [testing, setTesting] = useState(false);
  const [usb, setUsb] = useState<{ index: number; source: string; width: number; height: number }[] | null>(null);

  async function testSource() {
    setTesting(true); setTest(null);
    try { setTest(await post<SourceTest>("/api/devices/test-source", { source: form.source, kind: form.kind })); }
    catch (e) { setTest({ ok: false, error: missing(e) ? NOT_YET : (e as Error).message }); } finally { setTesting(false); }
  }
  async function probeUsb() {
    setTesting(true);
    try { const r = await api<{ index: number; source: string; width: number; height: number }[]>("/api/devices/probe-usb"); setUsb(r); if (!r.length) toast("No USB cameras found on the server"); else setForm((f) => ({ ...f, source: r[0].source })); }
    catch (e) { toast.error(missing(e) ? NOT_YET : (e as Error).message); } finally { setTesting(false); }
  }
  async function restart(d: Dev) {
    try { await post(`/api/devices/${d.id}/restart`); toast.success(`Restarting ${d.name}`); }
    catch (e) { toast.error(missing(e) ? NOT_YET : (e as Error).message); }
  }
  async function setEnabled(d: Dev, enabled: boolean) {
    try { await patch(`/api/devices/${d.id}`, { enabled }); toast.success(`${d.name} ${enabled ? "enabled" : "disabled"}`); store.refreshDevices(); }
    catch (e) { toast.error(missing(e) ? NOT_YET : (e as Error).message); }
  }

  async function add(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    try {
      const body = form.kind === "phone" ? { name: form.name } : { name: form.name, kind: form.kind, source: form.source };
      const d = await post<Dev>("/api/devices", body);
      await store.refreshDevices(); // show it immediately (no reload needed)
      toast.success(`${d.name} registered`);
      setAdding(false); setForm({ name: "", kind: "phone", source: "" }); setTest(null); setUsb(null);
      if (form.kind === "phone") setPair(d);
    } catch (err) { toast.error((err as Error).message); } finally { setBusy(false); }
  }
  async function remove(d: Dev) {
    if (!confirm(`Delete ${d.name}? Its pairing link stops working.`)) return;
    await del(`/api/devices/${d.id}`); await store.refreshDevices(); toast(`${d.name} deleted`);
  }
  async function setRole(d: Dev, role: string) {
    try { await patch(`/api/sensors/devices/${d.id}`, { role }); toast.success(`${d.name} set to ${role}`); store.refreshDevices(); }
    catch (e) { toast.error((e as ApiError).status === 404 ? "Device roles need the sensor-fusion update on the server" : (e as Error).message); }
  }
  const K = KINDS.find((k) => k.value === form.kind)!;

  return (
    <div className="p-4 lg:p-6">
      <PageHeader title="Devices" subtitle={`${online.size} online · ${devices.length} registered`} icon={<MonitorSmartphone size={20} />}
        actions={isAdmin(user) && <Button variant="primary" onClick={() => setAdding(true)}><Plus size={15} /> Add device</Button>} />
      {needsHost && !prefs.sensorHost && (
        <div className="mb-4 flex items-center gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-sm text-amber-200">
          <TriangleAlert size={17} /> <span className="flex-1">You're on localhost, so phone links need the laptop's LAN IP. Open a device's QR panel to set it once, or open this dashboard via the LAN IP.</span>
        </div>
      )}
      {devices.length === 0 ? (
        <EmptyState icon={<Smartphone size={22} />} title="No devices registered" action={isAdmin(user) && <Button variant="primary" onClick={() => setAdding(true)}>Add your first device</Button>}>
          Any phone becomes a sensor unit: camera, GPS and motion sensors stream to this server over Wi-Fi.
        </EmptyState>
      ) : (
        <div className="grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
          {devices.map((d) => {
            const on = online.has(d.id);
            const h = health[d.id];
            const fs = frameStats[d.id];
            const last = imu[d.id]?.at(-1) as { battery?: number; activity?: string; state?: string } | undefined;
            const g = gps[d.id]?.at(-1);
            const kind = KINDS.find((k) => k.value === (d.kind ?? "phone")) ?? KINDS[0];
            return (
              <Card key={d.id} id={`device-${d.id}`} className={cn(focusId === d.id && highlightCls, "overflow-hidden transition", on && "border-emerald-500/25")}>
                <div className="flex items-start gap-3 p-4">
                  <div className="grid h-11 w-11 shrink-0 place-items-center rounded-xl" style={{ background: `${deviceColor(d.id)}1a`, color: deviceColor(d.id) }}><kind.icon size={20} /></div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2"><span className="truncate font-semibold text-white">{d.name}</span><StatusDot online={on} /></div>
                    <div className="truncate text-xs text-slate-500">{kind.label} · #{d.id}{d.role ? ` · ${d.role}` : ""}{d.source ? ` · ${d.source}` : ""}</div>
                  </div>
                  <Badge tone={on ? "green" : "slate"}>{on ? "Online" : "Offline"}</Badge>
                </div>
                <div className="grid grid-cols-3 gap-px border-y border-line bg-line text-center">
                  {[["Video", on && fs ? `${fs.fps} fps` : "—"], ["GPS", g ? `±${Math.round(g.accuracy ?? 0)} m` : d.last_lat != null ? "last fix" : "—"], ["Motion", on && last ? titleCase(last.activity ?? last.state ?? "—") : "—"]].map(([k, v]) => (
                    <div key={k} className="bg-bg-panel px-2 py-2"><div className="text-[10px] uppercase tracking-wider text-slate-500">{k}</div><div className="truncate text-sm text-slate-200">{v}</div></div>
                  ))}
                </div>
                {on && (wearable[d.id]?.visibility === "hidden" || wearable[d.id]?.imu_live === false) && (
                  <div className="flex items-center gap-2 border-b border-amber-500/20 bg-amber-500/10 px-4 py-1.5 text-xs text-amber-200">
                    <TriangleAlert size={13} /> Phone app in background: falls are not covered{wearable[d.id]?.reason ? ` (${wearable[d.id]!.reason})` : ""}
                  </div>
                )}
                {on && wearable[d.id]?.errors && Object.keys(wearable[d.id]!.errors!).length > 0 && (
                  <div className="border-b border-red-500/20 bg-red-500/10 px-4 py-1.5 text-xs text-red-200">
                    {Object.entries(wearable[d.id]!.errors!).map(([k, v]) => `${k.toUpperCase()}: ${v}`).join(" · ")}
                  </div>
                )}
                <div className="flex items-center gap-2 px-4 py-2.5 text-xs text-slate-500">
                  <span className="flex-1 truncate">{on ? (h ? `Health: ${h.state}${h.latency_ms != null ? ` · ${h.latency_ms} ms` : ""}` : "Streaming") : d.last_seen ? `Last seen ${timeAgo(d.last_seen)}` : "Never connected"}</span>
                  {last?.battery != null && <span>🔋 {Math.round(last.battery * (last.battery <= 1 ? 100 : 1))}%</span>}
                </div>
                <div className="flex items-center gap-1 border-t border-line px-2 py-1.5">
                  {(d.kind ?? "phone") === "phone" && <Button size="sm" variant="ghost" onClick={() => setPair(d)}><QrCode size={14} /> Pair / QR</Button>}
                  {on && <Link to={`/live?device=${d.id}`}><Button size="sm" variant="ghost"><ExternalLink size={14} /> Live</Button></Link>}
                  {on && (d.kind ?? "phone") === "phone" && isAdmin(user) && <Button size="sm" variant="ghost" aria-label={`Stream quality for ${d.name}`} title="Stream quality" onClick={() => setStream(d)}><SlidersHorizontal size={14} /></Button>}
                  {(on || (d.kind ?? "phone") !== "phone") && isAdmin(user) && <Button size="sm" variant="ghost" aria-label={`Restart ${d.name}`} title="Restart camera" onClick={() => restart(d)}><RotateCcw size={14} /></Button>}
                  {isAdmin(user) && <Button size="sm" variant="ghost" aria-label={`Privacy zones for ${d.name}`} title="Privacy zones and face blur" onClick={() => setPrivacy(d)}
                    className={cn((d.privacy_masks?.length || (d.blur_faces && d.blur_faces !== "off")) && "text-brand")}><EyeOff size={14} /></Button>}
                  {(d.kind ?? "phone") !== "phone" && isAdmin(user) && <Switch checked={d.enabled !== false} onChange={(v) => setEnabled(d, v)} />}
                  {isAdmin(user) && (
                    <Select className="ml-auto h-8 w-40 text-xs" value={d.role ?? ""} onChange={(e) => setRole(d, e.target.value)} title="Sensor role">
                      <option value="" disabled>Role…</option><option value="both">Camera + wearable</option><option value="camera">Camera only</option><option value="wearable">Wearable only</option>
                    </Select>
                  )}
                  {isAdmin(user) && <button onClick={() => remove(d)} title="Delete" className="rounded p-1.5 text-slate-500 hover:bg-red-500/10 hover:text-red-300"><Trash2 size={14} /></button>}
                </div>
              </Card>
            );
          })}
        </div>
      )}

      <Modal open={adding} onClose={() => setAdding(false)} title="Add device" footer={<><Button variant="ghost" onClick={() => setAdding(false)}>Cancel</Button><Button variant="primary" type="submit" form="dev" loading={busy}>Add device</Button></>}>
        <form id="dev" onSubmit={add} className="space-y-4">
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            {KINDS.map((k) => (
              <button type="button" key={k.value} onClick={() => setForm({ ...form, kind: k.value })}
                className={cn("flex flex-col items-center gap-1 rounded-lg border p-3 text-xs transition", form.kind === k.value ? "border-brand/60 bg-brand/10 text-white" : "border-line text-slate-400 hover:border-line-strong")}>
                <k.icon size={18} />{k.label}
              </button>
            ))}
          </div>
          <Field label="Name"><Input required value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} placeholder={form.kind === "phone" ? "Guard 1 phone" : "Main gate camera"} /></Field>
          {form.kind !== "phone" && <>
            <Field label="Source" hint={K.help}>
              <div className="flex gap-2">
                <Input required value={form.source} onChange={(e) => { setForm({ ...form, source: e.target.value }); setTest(null); }} placeholder={K.help} />
                {form.kind === "usb" && <Button type="button" variant="outline" onClick={probeUsb} loading={testing && !form.source}><ScanSearch size={14} /> Detect</Button>}
                <Button type="button" variant="outline" onClick={testSource} loading={testing} disabled={!form.source}>Test</Button>
              </div>
            </Field>
            {usb && usb.length > 0 && (
              <div className="flex flex-wrap gap-2">{usb.map((u) => <button type="button" key={u.index} onClick={() => setForm({ ...form, source: u.source })} className={cn("rounded-md px-2 py-1 text-xs ring-1", form.source === u.source ? "bg-brand/15 text-brand ring-brand/40" : "text-slate-300 ring-line")}>Camera {u.index} · {u.width}×{u.height}</button>)}</div>
            )}
            {test && (
              <div className={cn("rounded-lg border p-3 text-sm", test.ok ? "border-emerald-500/30 bg-emerald-500/5" : "border-red-500/30 bg-red-500/5")}>
                <div className="flex items-center gap-2">{test.ok ? <CheckCircle2 size={16} className="text-emerald-400" /> : <XCircle size={16} className="text-red-400" />}
                  <span className={test.ok ? "text-emerald-200" : "text-red-200"}>{test.ok ? `Connected · ${test.width}×${test.height}${test.fps ? ` @ ${Math.round(test.fps)} fps` : ""}` : test.error ?? "Could not open the source"}</span></div>
                {!test.ok && <p className="mt-1.5 text-xs text-slate-400">{TEST_HINT[form.kind] ?? ""}</p>}
                {test.preview && <img src={test.preview} alt="Test frame from the camera" className="mt-2 w-full rounded border border-line" />}
              </div>
            )}
          </>}
          {form.kind === "phone" && <p className="text-xs text-slate-500">{K.help}</p>}
        </form>
      </Modal>
      <PairModal d={pair} onClose={() => setPair(null)} />
      <StreamModal d={stream} onClose={() => setStream(null)} />
      <PrivacyEditor device={privacy} onClose={() => setPrivacy(null)} onSaved={() => store.refreshDevices()} />
    </div>
  );
}
