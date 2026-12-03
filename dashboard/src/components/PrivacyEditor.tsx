// Privacy zones and face anonymisation for one camera (PR #5 backend: PUT /api/devices/{id}/privacy).
// Zones are blacked out in live view, recordings and snapshots, and ignored by the detectors.
import { MouseEvent, useEffect, useRef, useState } from "react";
import { EyeOff, Trash2, Undo2 } from "lucide-react";
import { toast } from "sonner";
import { ApiError, authUrl, Device, put } from "@/lib/api";
import { Button, Field, Modal, Select } from "@/components/ui";

type Pt = [number, number];
const BLUR = [
  { value: "off", label: "Off" },
  { value: "unknown", label: "Blur unknown people (enrolled people stay visible)" },
  { value: "all", label: "Blur everyone" },
];

export default function PrivacyEditor({ device, onClose, onSaved }: { device: Device | null; onClose: () => void; onSaved: () => void }) {
  const [zones, setZones] = useState<Pt[][]>([]);
  const [draft, setDraft] = useState<Pt[]>([]);
  const [blur, setBlur] = useState("off");
  const [noFrame, setNoFrame] = useState(false);
  const [busy, setBusy] = useState(false);
  const canvas = useRef<HTMLCanvasElement>(null);
  const img = useRef<HTMLImageElement | null>(null);

  useEffect(() => {
    if (!device) return;
    setZones((device.privacy_masks as Pt[][]) || []); setDraft([]); setBlur(device.blur_faces || "off"); setNoFrame(false);
    const im = new Image();
    im.onload = () => { img.current = im; setDraft((d) => [...d]); };
    im.onerror = () => setNoFrame(true);
    im.src = authUrl(`/api/devices/${device.id}/snapshot.jpg`) + `&t=${Date.now()}`;
  }, [device]);

  useEffect(() => {
    const c = canvas.current; if (!c) return;
    const im = img.current;
    c.width = im?.naturalWidth || 640; c.height = im?.naturalHeight || 360;
    const ctx = c.getContext("2d")!;
    if (im) ctx.drawImage(im, 0, 0); else { ctx.fillStyle = "#0b1220"; ctx.fillRect(0, 0, c.width, c.height); }
    const path = (pts: Pt[], fill: string, close = true) => {
      if (!pts.length) return;
      ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x * c.width, y * c.height) : ctx.moveTo(x * c.width, y * c.height)));
      if (close) ctx.closePath();
      ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = "#f43f5e"; ctx.lineWidth = 2; ctx.stroke();
    };
    zones.forEach((z) => path(z, "rgba(0,0,0,0.88)"));
    path(draft, "rgba(244,63,94,0.25)", draft.length >= 3);
    ctx.fillStyle = "#f43f5e";
    draft.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(x * c.width, y * c.height, 4, 0, Math.PI * 2); ctx.fill(); });
  }, [zones, draft, device]);

  if (!device) return null;
  const click = (e: MouseEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    setDraft([...draft, [+((e.clientX - r.left) / r.width).toFixed(4), +((e.clientY - r.top) / r.height).toFixed(4)]]);
  };
  const closeZone = () => { if (draft.length >= 3) { setZones([...zones, draft]); setDraft([]); } };
  const save = async () => {
    setBusy(true);
    try {
      await put(`/api/devices/${device.id}/privacy`, { masks: draft.length >= 3 ? [...zones, draft] : zones, blur_faces: blur });
      toast.success(`Privacy settings saved for ${device.name}`); onSaved(); onClose();
    } catch (e) {
      toast.error([404, 405].includes((e as ApiError).status) ? "Privacy zones need the camera-reliability update on the server" : (e as Error).message);
    } finally { setBusy(false); }
  };

  return (
    <Modal open onClose={onClose} wide title={<span className="flex items-center gap-2"><EyeOff size={16} /> Privacy · {device.name}</span>}
      footer={<><Button variant="ghost" onClick={onClose}>Cancel</Button><Button variant="primary" onClick={save} loading={busy}>Save</Button></>}>
      <div className="space-y-3">
        <p className="text-sm text-slate-400">Click on the image to outline an area, then press <b className="text-slate-200">Close zone</b>. Zones are blacked out in live view, recordings and snapshots, and nobody is detected inside them.</p>
        <canvas ref={canvas} onClick={click} aria-label="Camera image: click to add zone points" className="w-full cursor-crosshair rounded-lg border border-line bg-black" />
        {noFrame && <p className="text-xs text-amber-300">No live frame from this camera yet. You can still draw zones on the blank canvas.</p>}
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" variant="outline" onClick={closeZone} disabled={draft.length < 3}>Close zone</Button>
          <Button size="sm" variant="ghost" onClick={() => setDraft(draft.slice(0, -1))} disabled={!draft.length}><Undo2 size={14} /> Undo point</Button>
          <Button size="sm" variant="ghost" onClick={() => { setZones([]); setDraft([]); }} disabled={!zones.length && !draft.length}><Trash2 size={14} /> Clear all</Button>
          <span className="ml-auto text-xs text-slate-500">{zones.length} zone{zones.length === 1 ? "" : "s"}{draft.length ? ` · drawing (${draft.length} points)` : ""}</span>
        </div>
        <Field label="Face anonymisation">
          <Select value={blur} onChange={(e) => setBlur(e.target.value)}>{BLUR.map((b) => <option key={b.value} value={b.value}>{b.label}</option>)}</Select>
        </Field>
      </div>
    </Modal>
  );
}
