// Draws the latest JPEG frame + detection overlays (boxes, skeleton, track id, action, identity) on a canvas.
import { PointerEvent as RPointerEvent, useEffect, useMemo, useRef, useState, WheelEvent as RWheelEvent } from "react";
import { useNavigate } from "react-router-dom";
import { Activity, Camera, Circle, Expand, Maximize2, Minimize2, MoreVertical, RotateCw, Settings2, ShieldAlert, Square, Users, VideoOff, ZoomIn, ZoomOut } from "lucide-react";
import { parseTs, post } from "@/lib/api";
import { toast } from "sonner";
import { canOperate, useAuth } from "@/lib/auth";
import { FrameMsg, useLive, useLiveStore } from "@/lib/live";
import { usePrefs } from "@/lib/prefs";
import { cn, deviceColor, titleCase } from "@/lib/utils";
import { Badge, Menu, MenuItem, MenuSep, StatusDot } from "./ui";

/** Most recent open alert on this camera if it is younger than `ms` (drives the alarm flash). */
function useRecentAlert(deviceId: number, ms = 15000) {
  const events = useLive((s) => s.events);
  const latest = useMemo(() => events.find((e) => e.device_id === deviceId && e.alert && !e.acknowledged_at && (e.severity === "high" || e.severity === "critical")), [events, deviceId]);
  const [, force] = useState(0);
  const age = latest ? Date.now() - parseTs(latest.ts).getTime() : Infinity;
  useEffect(() => { if (age < ms) { const t = setTimeout(() => force((n) => n + 1), ms - age + 50); return () => clearTimeout(t); } }, [age, ms]);
  return age < ms ? latest : null;
}

const SKELETON = [[5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 1], [0, 2], [1, 3], [2, 4]];
// Only real incidents get a warning colour; everyday activity (walking, sitting, lying, running...) stays neutral.
const DANGER_ACTIONS = new Set(["falling", "fall", "punching", "kicking", "fighting", "pushing"]);
const WARN_ACTIONS = new Set(["climbing", "hands_up"]);

function drawBracket(ctx: CanvasRenderingContext2D, x1: number, y1: number, x2: number, y2: number) {
  const l = Math.max(8, Math.min(22, (x2 - x1) * 0.18));
  ctx.beginPath();
  ctx.moveTo(x1, y1 + l); ctx.lineTo(x1, y1); ctx.lineTo(x1 + l, y1);
  ctx.moveTo(x2 - l, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + l);
  ctx.moveTo(x2, y2 - l); ctx.lineTo(x2, y2); ctx.lineTo(x2 - l, y2);
  ctx.moveTo(x1 + l, y2); ctx.lineTo(x1, y2); ctx.lineTo(x1, y2 - l);
  ctx.stroke();
}

const PAIR_TEXT: Record<string, string> = { interaction: "together", approach: "approaching", touching: "touching", fight: "fight" };

/** Two people interacting: a dashed line between their boxes with the interaction's name in the middle. */
function drawPairs(ctx: CanvasRenderingContext2D, f: FrameMsg, scale: number) {
  const byTrack = new Map(f.detections.map((d) => [d.track_id, d]));
  for (const p of f.pairs ?? []) {
    const a = byTrack.get(p.a), b = byTrack.get(p.b);
    if (!a || !b) continue;
    const ax = (a.bbox[0] + a.bbox[2]) / 2 * f.width, ay = (a.bbox[1] * 0.6 + a.bbox[3] * 0.4) * f.height;
    const bx = (b.bbox[0] + b.bbox[2]) / 2 * f.width, by = (b.bbox[1] * 0.6 + b.bbox[3] * 0.4) * f.height;
    const danger = DANGER_ACTIONS.has(p.label) || p.label === "fight";
    const color = danger ? "#fb7185" : "#fcd34d";
    ctx.strokeStyle = color; ctx.lineWidth = 2 * scale; ctx.setLineDash([7 * scale, 5 * scale]);
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke(); ctx.setLineDash([]);
    const text = titleCase(PAIR_TEXT[p.label] ?? p.label);
    const w = ctx.measureText(text).width + 12 * scale, h = 18 * scale, mx = (ax + bx) / 2, my = (ay + by) / 2;
    ctx.fillStyle = color; ctx.globalAlpha = 0.95; ctx.fillRect(mx - w / 2, my - h / 2, w, h); ctx.globalAlpha = 1;
    ctx.fillStyle = "#020617"; ctx.fillText(text, mx - w / 2 + 6 * scale, my + h / 2 - 5 * scale);
  }
}

export function renderFrame(c: HTMLCanvasElement, img: HTMLImageElement, f: FrameMsg, opts: { boxes: boolean; skeleton: boolean }) {
  if (c.width !== f.width || c.height !== f.height) { c.width = f.width; c.height = f.height; }
  const ctx = c.getContext("2d")!;
  ctx.drawImage(img, 0, 0, f.width, f.height);
  const scale = Math.max(1, f.width / 640);
  ctx.font = `600 ${Math.round(12 * scale)}px Inter, system-ui, sans-serif`;
  const placed: [number, number, number, number][] = []; // label rects already drawn (avoid overlaps)
  if (opts.boxes && f.pairs?.length) drawPairs(ctx, f, scale);
  for (const d of f.detections) {
    const x1 = d.bbox[0] * f.width, y1 = d.bbox[1] * f.height, x2 = d.bbox[2] * f.width, y2 = d.bbox[3] * f.height;
    const act = (d.action || "").toLowerCase();
    const color = DANGER_ACTIONS.has(act) ? "#fb7185" : WARN_ACTIONS.has(act) ? "#fbbf24" : d.person_id ? "#a7f3d0" : "#7dd3fc";
    if (opts.skeleton && d.keypoints) {
      ctx.strokeStyle = "rgba(167,139,250,.9)"; ctx.lineWidth = 2 * scale;
      for (const [a, b] of SKELETON) {
        const p = d.keypoints[a], q = d.keypoints[b];
        if (!p || !q || p[2] < 0.4 || q[2] < 0.4) continue;
        ctx.beginPath(); ctx.moveTo(p[0] * f.width, p[1] * f.height); ctx.lineTo(q[0] * f.width, q[1] * f.height); ctx.stroke();
      }
      ctx.fillStyle = "#e9d5ff";
      for (const p of d.keypoints) if (p[2] >= 0.4) { ctx.beginPath(); ctx.arc(p[0] * f.width, p[1] * f.height, 2.2 * scale, 0, Math.PI * 2); ctx.fill(); }
    }
    if (opts.boxes) {
      const faceOnly = d.source === "face"; // body out of frame: dashed box around the face track
      ctx.strokeStyle = color; ctx.globalAlpha = faceOnly ? 0.9 : 0.25; ctx.lineWidth = (faceOnly ? 1.5 : 1) * scale;
      ctx.setLineDash(faceOnly ? [6 * scale, 4 * scale] : []); ctx.strokeRect(x1, y1, x2 - x1, y2 - y1); ctx.setLineDash([]);
      ctx.globalAlpha = 1; ctx.lineWidth = 2.5 * scale; if (!faceOnly) drawBracket(ctx, x1, y1, x2, y2);
      if (d.face_bbox && !faceOnly) {
        const [fa, fb, fc, fd] = d.face_bbox;
        ctx.strokeStyle = d.person_id ? "#fbbf24" : "#a78bfa"; ctx.lineWidth = 1.2 * scale;
        ctx.strokeRect(fa * f.width, fb * f.height, (fc - fa) * f.width, (fd - fb) * f.height);
      }
      const ext = d as typeof d & { wearer_name?: string };
      const conf = d.action_conf != null ? ` ${Math.round(d.action_conf * 100)}%` : "";
      const label = `#${d.track_id}${d.global_id ? " " + d.global_id : ""}  ${titleCase(faceOnly ? "face" : d.action && d.action !== "unknown" ? d.action : "person")}${conf}${d.person_name ? "  ·  " + d.person_name : d.identity_name ? "  ·  " + d.identity_name : ""}${ext.wearer_name ? "  ⌚ " + ext.wearer_name : ""}`;
      const h = 18 * scale, w = ctx.measureText(label).width + 10 * scale;
      let ly = y1 - h - 2 < 0 ? y1 + 2 : y1 - h - 2;
      // people standing close together: stack labels instead of drawing them over each other
      for (let i = 0; i < 6 && placed.some(([px, py, pw, ph]) => x1 < px + pw && x1 + w > px && ly < py + ph && ly + h > py); i++) ly += h + 2;
      placed.push([x1, ly, w, h]);
      ctx.fillStyle = color; ctx.globalAlpha = 0.9; ctx.fillRect(x1, ly, w, h); ctx.globalAlpha = 1;
      ctx.fillStyle = "#020617"; ctx.fillText(label, x1 + 5 * scale, ly + h - 5 * scale);
    }
  }
}

export default function VideoTile({ deviceId, name, className, onExpand, compact, zoomable }: { deviceId: number; name: string; className?: string; onExpand?: () => void; compact?: boolean; /** mouse-wheel digital zoom + drag to pan */ zoomable?: boolean }) {
  const nav = useNavigate();
  const alarm = useRecentAlert(deviceId);
  const [zoom, setZoom] = useState({ k: 1, x: 0, y: 0 });
  const wrapInner = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number; ox: number; oy: number } | null>(null);
  const clampZoom = (k: number, x: number, y: number) => { const m = (k - 1) / 2; return { k, x: Math.max(-m, Math.min(m, x)), y: Math.max(-m, Math.min(m, y)) }; };
  const zoomAt = (k: number, fx = 0.5, fy = 0.5) => setZoom((z) => {
    const nk = Math.max(1, Math.min(6, k));
    // keep the point under the cursor fixed while zooming (offsets are in fractions of the tile)
    const px = (fx - 0.5 - z.x) / z.k, py = (fy - 0.5 - z.y) / z.k;
    return nk === 1 ? { k: 1, x: 0, y: 0 } : clampZoom(nk, fx - 0.5 - px * nk, fy - 0.5 - py * nk);
  });
  const onWheel = (e: RWheelEvent<HTMLDivElement>) => {
    if (!zoomable) return;
    const r = e.currentTarget.getBoundingClientRect();
    zoomAt(zoom.k * (e.deltaY < 0 ? 1.25 : 0.8), (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
  };
  const onDown = (e: RPointerEvent<HTMLDivElement>) => { if (zoom.k > 1) { drag.current = { x: e.clientX, y: e.clientY, ox: zoom.x, oy: zoom.y }; e.currentTarget.setPointerCapture(e.pointerId); } };
  const onMove = (e: RPointerEvent<HTMLDivElement>) => {
    if (!drag.current) return;
    const r = e.currentTarget.getBoundingClientRect();
    setZoom((z) => clampZoom(z.k, drag.current!.ox + (e.clientX - drag.current!.x) / r.width, drag.current!.oy + (e.clientY - drag.current!.y) / r.height));
  };
  useEffect(() => {
    if (!zoomable || !wrapInner.current) return;
    const el = wrapInner.current; // stop the page from scrolling while zooming the picture
    const h = (e: WheelEvent) => e.preventDefault();
    el.addEventListener("wheel", h, { passive: false });
    return () => el.removeEventListener("wheel", h);
  }, [zoomable]);
  const restart = async () => {
    try { await post(`/api/devices/${deviceId}/restart`); toast.success(`Restarting the stream on ${name}`, { description: "The picture should return within a few seconds." }); }
    catch (e) { toast.error("Could not restart the stream", { description: (e as Error).message }); }
  };
  const canvas = useRef<HTMLCanvasElement>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const store = useLiveStore();
  const stats = useLive((s) => s.frameStats[deviceId]);
  const health = useLive((s) => s.health[deviceId]);
  const isOnline = useLive((s) => s.online.has(deviceId));
  const { user } = useAuth();
  const [prefs] = usePrefs();
  const [hasFrame, setHasFrame] = useState(false);
  const [stale, setStale] = useState(false);
  const [fs, setFs] = useState(false);
  const lastFrame = useRef(0);
  const optsRef = useRef({ boxes: prefs.showBoxes, skeleton: prefs.showSkeleton });
  optsRef.current = { boxes: prefs.showBoxes, skeleton: prefs.showSkeleton };

  // Only stream video while the tile is on screen (scrolled away = the server stops sending it).
  const [inView, setInView] = useState(true);
  useEffect(() => {
    const el = wrap.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver(([e]) => setInView(e.isIntersecting), { rootMargin: "200px" });
    io.observe(el);
    return () => io.disconnect();
  }, []);

  useEffect(() => {
    if (!inView) return;
    lastFrame.current = 0; setStale(false);
    let busy = false;
    const img = new Image();
    const off = store.onFrame(deviceId, (f) => {
      if (busy) return; // drop frames while the previous one is still decoding
      busy = true;
      img.onload = () => {
        busy = false;
        if (canvas.current) renderFrame(canvas.current, img, f, optsRef.current);
        lastFrame.current = Date.now();
        setHasFrame(true);
      };
      img.onerror = () => { busy = false; };
      img.src = `data:image/jpeg;base64,${f.jpeg}`;
    });
    const t = setInterval(() => setStale(lastFrame.current > 0 && Date.now() - lastFrame.current > 4000), 1000);
    return () => { off(); clearInterval(t); };
  }, [deviceId, store, inView]);

  useEffect(() => {
    const h = () => setFs(document.fullscreenElement === wrap.current);
    document.addEventListener("fullscreenchange", h);
    return () => document.removeEventListener("fullscreenchange", h);
  }, []);

  const recording = !!stats?.recording;
  const toggleRec = () => {
    if (!store.send({ type: "record", device_id: deviceId, action: recording ? "stop" : "start" })) toast.error("Not connected to the server");
    else toast(recording ? `Stopping recording on ${name}` : `Recording started on ${name}`);
  };
  const snapshot = () => {
    if (!canvas.current || !hasFrame) return;
    const a = document.createElement("a");
    a.href = canvas.current.toDataURL("image/jpeg", 0.92);
    a.download = `${name.replace(/\W+/g, "_")}_${new Date().toISOString().replace(/[:.]/g, "-")}.jpg`;
    a.click();
    toast.success("Snapshot saved");
  };
  const fullscreen = () => (document.fullscreenElement ? document.exitFullscreen() : wrap.current?.requestFullscreen());
  const live = isOnline && hasFrame && !stale;
  const color = deviceColor(deviceId);
  const hstate = health?.state;

  return (
    <div ref={wrap} className={cn("theme-dark group relative overflow-hidden rounded-xl border bg-black transition-shadow", alarm ? (alarm.severity === "critical" ? "border-rose-400/80 animate-alarm-flash" : "border-amber-400/60") : recording ? "border-rose-400/50" : "border-line hover:border-line-strong", className)}>
      <div ref={wrapInner} className={cn("relative aspect-video w-full overflow-hidden", zoom.k > 1 && "cursor-grab active:cursor-grabbing")}
        onWheel={onWheel} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={() => (drag.current = null)} onDoubleClick={() => zoomable && zoomAt(zoom.k > 1 ? 1 : 2.5)}>
        <canvas ref={canvas} className={cn("absolute inset-0 h-full w-full object-contain transition-transform duration-150 ease-out", !hasFrame && "opacity-0")}
          style={zoom.k > 1 ? { transform: `translate(${zoom.x * 100}%, ${zoom.y * 100}%) scale(${zoom.k})` } : undefined} />
        {alarm && (
          <button onClick={(e) => { e.stopPropagation(); nav(`/alerts?event=${alarm.id}`); }}
            className={cn("absolute inset-x-0 top-9 z-10 mx-auto flex w-max max-w-[90%] items-center gap-2 rounded-full px-3 py-1 text-xs font-semibold tracking-wide text-white backdrop-blur animate-pop-in", alarm.severity === "critical" ? "bg-rose-600/85" : "bg-amber-600/85")}>
            <ShieldAlert size={13} /> {titleCase(alarm.type)} · {alarm.severity}
          </button>
        )}
        {zoom.k > 1 && (
          <div className="absolute right-2 top-9 z-10 flex items-center gap-1 rounded-md bg-black/70 px-1.5 py-0.5 font-mono text-[11px] text-white backdrop-blur">
            {zoom.k.toFixed(1)}× <button className="ml-1 text-brand hover:underline" onClick={(e) => { e.stopPropagation(); setZoom({ k: 1, x: 0, y: 0 }); }}>reset</button>
          </div>
        )}
        {(!hasFrame || !isOnline) && (
          <div className="scanlines absolute inset-0 grid place-items-center bg-gradient-to-br from-slate-900 to-black">
            <div className="flex flex-col items-center gap-2 text-slate-500">
              <VideoOff size={compact ? 22 : 32} />
              <span className="font-mono text-xs tracking-[.25em]">{isOnline ? "WAITING FOR VIDEO" : "NO SIGNAL"}</span>
            </div>
          </div>
        )}
        {stale && hasFrame && isOnline && <div className="absolute inset-0 grid place-items-center bg-black/50 font-mono text-xs tracking-[.25em] text-amber-300">STREAM STALLED</div>}

        {/* top overlay */}
        <div className="pointer-events-none absolute inset-x-0 top-0 flex items-center gap-2 bg-gradient-to-b from-black/80 to-transparent px-3 pb-6 pt-2">
          <span className="h-2 w-2 rounded-full" style={{ background: color }} />
          <span className="truncate text-sm font-semibold text-white drop-shadow">{name}</span>
          {live && <span className="flex items-center gap-1 rounded bg-black/50 px-1.5 text-[10px] font-semibold tracking-wider text-emerald-300"><span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />LIVE</span>}
          {recording && <span className="flex items-center gap-1 rounded bg-black/60 px-1.5 text-[10px] font-bold text-red-400"><Circle size={8} fill="currentColor" className="animate-pulse" /> REC</span>}
          {stats?.labeling && stats.labeling.state !== "done" && (
            <span className="rounded bg-violet-600/90 px-1.5 text-[10px] font-bold text-white">
              {stats.labeling.state === "countdown" ? `LABEL IN ${Math.ceil(stats.labeling.remaining)}s` : `LABELLING ${titleCase(stats.labeling.label)} · ${Math.ceil(stats.labeling.remaining)}s`}
            </span>
          )}
          <span className="ml-auto font-mono text-[11px] text-slate-300">{new Date().toLocaleTimeString([], { hour12: false })}</span>
        </div>

        {/* bottom overlay */}
        <div className="absolute inset-x-0 bottom-0 flex items-center gap-2 bg-gradient-to-t from-black/85 to-transparent px-3 pb-2 pt-8">
          <div className="flex items-center gap-2 font-mono text-[11px] text-slate-300">
            <span className="flex items-center gap-1"><Users size={12} /> {stats?.people ?? 0}</span>
            {!compact && <span className="hidden whitespace-nowrap sm:inline">{stats?.fps ?? 0} fps</span>}
            {!compact && <span className="hidden whitespace-nowrap sm:inline">{stats?.latency ?? "-"} ms</span>}
            {health?.tamper && <Badge tone="red">Tamper: {health.tamper}</Badge>}
            {hstate && hstate !== "ok" && <Badge tone={hstate === "degraded" ? "amber" : "red"}>{hstate}</Badge>}
            {health?.low_light && <Badge tone="amber">low light</Badge>}
          </div>
          {!compact && stats?.actions?.length ? (
            <div className="hidden gap-1 md:flex">{stats.actions.slice(0, 3).map((a) => <Badge key={a} tone={DANGER_ACTIONS.has(a) ? "red" : "slate"}>{titleCase(a)}</Badge>)}</div>
          ) : null}
          <div className="ml-auto flex items-center gap-1 opacity-100 transition sm:opacity-0 sm:group-hover:opacity-100">
            {canOperate(user) && isOnline && (
              <button onClick={toggleRec} title={recording ? "Stop recording" : "Start recording"} aria-label={recording ? "Stop recording" : "Start recording"}
                className={cn("grid h-7 w-7 place-items-center rounded-md backdrop-blur", recording ? "bg-red-600 text-white" : "bg-white/10 text-white hover:bg-white/20")}>
                {recording ? <Square size={12} fill="currentColor" /> : <Circle size={12} fill="#ef4444" className="text-red-500" />}
              </button>
            )}
            {zoomable && <>
              <button onClick={() => zoomAt(zoom.k * 1.5)} title="Zoom in" aria-label="Zoom in" className="grid h-7 w-7 place-items-center rounded-md bg-white/10 text-white backdrop-blur hover:bg-white/20"><ZoomIn size={14} /></button>
              <button onClick={() => zoomAt(zoom.k / 1.5)} disabled={zoom.k <= 1} title="Zoom out" aria-label="Zoom out" className="grid h-7 w-7 place-items-center rounded-md bg-white/10 text-white backdrop-blur hover:bg-white/20 disabled:opacity-40"><ZoomOut size={14} /></button>
            </>}
            <button onClick={snapshot} title="Snapshot" aria-label="Snapshot" className="grid h-7 w-7 place-items-center rounded-md bg-white/10 text-white backdrop-blur hover:bg-white/20"><Camera size={14} /></button>
            {onExpand && <button onClick={onExpand} title="Focus" aria-label="Focus" className="grid h-7 w-7 place-items-center rounded-md bg-white/10 text-white backdrop-blur hover:bg-white/20"><Expand size={14} /></button>}
            <button onClick={fullscreen} title="Fullscreen" aria-label="Fullscreen" className="grid h-7 w-7 place-items-center rounded-md bg-white/10 text-white backdrop-blur hover:bg-white/20">{fs ? <Minimize2 size={14} /> : <Maximize2 size={14} />}</button>
            <Menu trigger={() => <button title="Camera menu" aria-label="Camera menu" className="grid h-7 w-7 place-items-center rounded-md bg-white/10 text-white backdrop-blur hover:bg-white/20"><MoreVertical size={14} /></button>}>
              {(close) => <div className="text-left">
                {canOperate(user) && <MenuItem icon={<RotateCw size={14} />} hint="Reconnect a frozen or broken stream" onClick={() => { close(); restart(); }}>Restart stream</MenuItem>}
                <MenuItem icon={<Activity size={14} />} hint="FPS, latency, drops, reconnects" onClick={() => { close(); nav(`/health?device=${deviceId}`); }}>Stream health</MenuItem>
                <MenuItem icon={<ShieldAlert size={14} />} hint="Alerts raised by this camera" onClick={() => { close(); nav(`/alerts?status=alerts&device=${deviceId}`); }}>Camera alerts</MenuItem>
                <MenuSep />
                <MenuItem icon={<Settings2 size={14} />} hint="Name, source, privacy zones" onClick={() => { close(); nav(`/devices?device=${deviceId}`); }}>Camera settings</MenuItem>
              </div>}
            </Menu>
          </div>
        </div>
      </div>
      {!compact && !isOnline && <div className="absolute right-2 top-2"><StatusDot online={false} /></div>}
    </div>
  );
}
