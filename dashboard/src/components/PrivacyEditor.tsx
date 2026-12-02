// Draw privacy zones on a camera snapshot (click to add points, "Close zone" to finish a polygon)
// and choose face anonymisation. Zones are blacked out in live view, recordings and snapshots,
// and ignored by the detectors. Saved via PUT /api/devices/{id}/privacy.
import { MouseEvent, useEffect, useRef, useState } from "react";
import { api, authUrl, Device } from "../lib/api";

type Pt = [number, number];

export default function PrivacyEditor({ device, onClose }: { device: Device; onClose: () => void }) {
  const [zones, setZones] = useState<Pt[][]>((device.privacy_masks as Pt[][]) || []);
  const [draft, setDraft] = useState<Pt[]>([]);
  const [blur, setBlur] = useState<string>(device.blur_faces || "off");
  const [err, setErr] = useState("");
  const [src] = useState(authUrl(`/api/devices/${device.id}/snapshot.jpg`) + `&t=${Date.now()}`);
  const canvas = useRef<HTMLCanvasElement>(null);
  const img = useRef<HTMLImageElement>(new Image());

  useEffect(() => {
    const draw = () => {
      const c = canvas.current, im = img.current;
      if (!c) return;
      c.width = im.naturalWidth || 640; c.height = im.naturalHeight || 360;
      const ctx = c.getContext("2d")!;
      if (im.complete && im.naturalWidth) ctx.drawImage(im, 0, 0); else { ctx.fillStyle = "#111"; ctx.fillRect(0, 0, c.width, c.height); }
      const path = (pts: Pt[], fill: string) => {
        if (!pts.length) return;
        ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x * c.width, y * c.height) : ctx.moveTo(x * c.width, y * c.height)));
        ctx.closePath(); ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = "#f43f5e"; ctx.lineWidth = 2; ctx.stroke();
      };
      zones.forEach((z) => path(z, "rgba(0,0,0,0.85)"));
      path(draft, "rgba(244,63,94,0.3)");
      draft.forEach(([x, y]) => { ctx.fillStyle = "#f43f5e"; ctx.fillRect(x * c.width - 3, y * c.height - 3, 6, 6); });
    };
    img.current.onload = draw; img.current.onerror = () => { setErr("No live frame yet: the zones can still be drawn on a blank canvas."); draw(); };
    if (img.current.src !== src) img.current.src = src;
    draw();
  }, [zones, draft, src]);

  const click = (e: MouseEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    setDraft([...draft, [+((e.clientX - r.left) / r.width).toFixed(4), +((e.clientY - r.top) / r.height).toFixed(4)]]);
  };
  const save = async () => {
    try {
      await api(`/api/devices/${device.id}/privacy`, { method: "PUT", body: JSON.stringify({ masks: draft.length >= 3 ? [...zones, draft] : zones, blur_faces: blur }) });
      onClose();
    } catch (ex) { setErr((ex as Error).message); }
  };

  return (
    <div className="card">
      <h3>Privacy: {device.name}</h3>
      <p className="muted">Click on the image to outline an area, then "Close zone". Zones are blacked out in live view, recordings and snapshots and are ignored by detection.</p>
      <canvas ref={canvas} onClick={click} style={{ width: "100%", maxWidth: 720, cursor: "crosshair", borderRadius: 8 }} />
      <div className="row-form">
        <button onClick={() => { if (draft.length >= 3) { setZones([...zones, draft]); setDraft([]); } }} disabled={draft.length < 3}>Close zone</button>
        <button onClick={() => setDraft([])} disabled={!draft.length}>Undo points</button>
        <button onClick={() => { setZones([]); setDraft([]); }}>Clear all zones</button>
        <label>Blur faces <select value={blur} onChange={(e) => setBlur(e.target.value)}>
          <option value="off">Off</option><option value="unknown">Unknown people</option><option value="all">Everyone</option>
        </select></label>
        <button onClick={save}>Save</button>
        <button className="link" onClick={onClose}>Cancel</button>
      </div>
      {err && <p className="muted">{err}</p>}
    </div>
  );
}
