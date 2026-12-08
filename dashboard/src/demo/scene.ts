// Synthetic CCTV scenes for the backend-free demo: people drawn from COCO keypoints, plus matching detections.
export type KP = [number, number, number][];
export interface Actor { id: number; x: number; y: number; h: number; vx: number; pose: "walk" | "stand" | "run" | "lying" | "punch" | "push" | "hands_up"; phase: number; color: string; action: string; person_id?: number | null; person_name?: string | null }

/** Keypoints (normalised 0-1) for a person with feet at (x,y) and height h (fractions of frame). */
export function keypoints(a: Actor, t: number): KP {
  const { x, y, h } = a;
  const s = Math.sin(t * (a.pose === "run" ? 14 : 8) + a.phase);
  const sw = a.pose === "walk" || a.pose === "run" ? s * (a.pose === "run" ? 0.09 : 0.06) : 0;
  const dir = Math.sign(a.vx) || 1;
  if (a.pose === "lying") {
    const L = h; // lying horizontally
    const yy = y - 0.02;
    const p = (fx: number, fy: number): [number, number, number] => [x + fx * L, yy + fy * L * 0.3, 0.9];
    return [p(-0.5, -0.1), p(-0.48, -0.15), p(-0.48, -0.05), p(-0.45, -0.18), p(-0.45, 0), p(-0.35, -0.2), p(-0.35, 0.05), p(-0.2, -0.3), p(-0.2, 0.15), p(-0.1, -0.35), p(-0.08, 0.2), p(0.05, -0.12), p(0.05, 0.05), p(0.25, -0.12), p(0.25, 0.08), p(0.45, -0.1), p(0.45, 0.1)];
  }
  const P = (fx: number, fy: number): [number, number, number] => [x + fx * h * 0.45, y - fy * h, 0.92];
  const headY = 0.93, sh = 0.8, hip = 0.5, knee = 0.27;
  let lw: [number, number] = [-0.32 + sw, 0.5], rw: [number, number] = [0.32 - sw, 0.5], le: [number, number] = [-0.3 + sw / 2, 0.64], re: [number, number] = [0.3 - sw / 2, 0.64];
  if (a.pose === "punch") { const pu = Math.max(0, Math.sin(t * 9 + a.phase)); rw = [dir * (0.35 + pu * 0.6), 0.78]; re = [dir * (0.25 + pu * 0.3), 0.76]; lw = [dir * 0.2, 0.82]; le = [dir * 0.05, 0.7]; }
  if (a.pose === "push") { const pu = Math.max(0, Math.sin(t * 6 + a.phase)); rw = [dir * (0.45 + pu * 0.35), 0.72]; lw = [dir * (0.4 + pu * 0.35), 0.68]; re = [dir * 0.3, 0.7]; le = [dir * 0.25, 0.66]; }
  if (a.pose === "hands_up") { lw = [-0.3, 1.12]; rw = [0.3, 1.12]; le = [-0.33, 0.95]; re = [0.33, 0.95]; }
  return [
    P(0.04 * dir, headY), P(-0.04, headY + 0.02), P(0.04, headY + 0.02), P(-0.09, headY), P(0.09, headY),
    P(-0.22, sh), P(0.22, sh), P(...le), P(...re), P(...lw), P(...rw),
    P(-0.14, hip), P(0.14, hip), P(-0.15 - sw, knee), P(0.15 + sw, knee), P(-0.15 - sw * 1.6, 0), P(0.15 + sw * 1.6, 0),
  ];
}

export function bbox(kp: KP): [number, number, number, number] {
  const xs = kp.map((p) => p[0]), ys = kp.map((p) => p[1]);
  const x1 = Math.min(...xs), x2 = Math.max(...xs), y1 = Math.min(...ys), y2 = Math.max(...ys);
  const pw = (x2 - x1) * 0.18 + 0.01, ph = (y2 - y1) * 0.12;
  return [Math.max(0, x1 - pw), Math.max(0, y1 - ph * 1.4), Math.min(1, x2 + pw), Math.min(1, y2 + ph * 0.3)];
}

const LIMBS = [[5, 7], [7, 9], [6, 8], [8, 10], [11, 13], [13, 15], [12, 14], [14, 16], [5, 6], [11, 12], [5, 11], [6, 12]];

export function drawPerson(ctx: CanvasRenderingContext2D, kp: KP, W: number, H: number, color: string) {
  const px = (i: number) => [kp[i][0] * W, kp[i][1] * H] as const;
  const scale = Math.hypot(px(5)[0] - px(15)[0], px(5)[1] - px(15)[1]) / 100;
  // shadow
  ctx.fillStyle = "rgba(0,0,0,.35)";
  ctx.beginPath(); ctx.ellipse((px(15)[0] + px(16)[0]) / 2, Math.max(px(15)[1], px(16)[1]) + 2, 22 * scale + 6, 5 * scale + 2, 0, 0, Math.PI * 2); ctx.fill();
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  // torso
  ctx.fillStyle = color; ctx.beginPath();
  for (const i of [5, 6, 12, 11]) { const [a, b] = px(i); i === 5 ? ctx.moveTo(a, b) : ctx.lineTo(a, b); }
  ctx.closePath(); ctx.fill();
  ctx.strokeStyle = color; ctx.lineWidth = Math.max(3, 11 * scale);
  for (const [a, b] of LIMBS) { ctx.beginPath(); ctx.moveTo(...px(a)); ctx.lineTo(...px(b)); ctx.stroke(); }
  ctx.strokeStyle = "#1f2937"; ctx.lineWidth = Math.max(3, 12 * scale);
  for (const [a, b] of [[11, 13], [13, 15], [12, 14], [14, 16]]) { ctx.beginPath(); ctx.moveTo(...px(a)); ctx.lineTo(...px(b)); ctx.stroke(); }
  const [hx, hy] = px(0);
  ctx.fillStyle = "#c08a64"; ctx.beginPath(); ctx.arc(hx, hy, Math.max(3, 9 * scale), 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "#1c1917"; ctx.beginPath(); ctx.arc(hx, hy - 2 * scale, Math.max(3, 9 * scale), Math.PI, 0); ctx.fill();
}

export type SceneKind = "gate" | "lobby" | "parking" | "corridor";

export function drawBackground(ctx: CanvasRenderingContext2D, W: number, H: number, kind: SceneKind) {
  const g = ctx.createLinearGradient(0, 0, 0, H);
  const pal: Record<SceneKind, [string, string, string]> = {
    gate: ["#3b4a5a", "#56606a", "#6b6f72"], lobby: ["#4a4038", "#7a6c5c", "#8f8577"],
    parking: ["#1f2a35", "#3a4148", "#4b5056"], corridor: ["#3d3f45", "#6b6e74", "#80838a"],
  };
  const [a, b, c] = pal[kind];
  g.addColorStop(0, a); g.addColorStop(0.45, b); g.addColorStop(1, c);
  ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = "rgba(255,255,255,.08)"; ctx.lineWidth = 1;
  const vy = H * 0.38, vx = W * 0.5;
  for (let i = -8; i <= 8; i++) { ctx.beginPath(); ctx.moveTo(vx + i * 6, vy); ctx.lineTo(vx + i * W * 0.18, H); ctx.stroke(); }
  for (let k = 1; k < 9; k++) { const y = vy + (H - vy) * (k / 9) ** 1.7; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }
  ctx.fillStyle = "rgba(0,0,0,.25)";
  if (kind === "gate") {
    ctx.fillStyle = "#2a3139"; ctx.fillRect(0, H * 0.12, W * 0.28, H * 0.3); ctx.fillRect(W * 0.72, H * 0.12, W * 0.28, H * 0.3);
    ctx.strokeStyle = "#9ca3af"; ctx.lineWidth = 3; for (let i = 0; i < 14; i++) { ctx.beginPath(); ctx.moveTo(W * 0.3 + i * W * 0.03, H * 0.16); ctx.lineTo(W * 0.3 + i * W * 0.03, H * 0.4); ctx.stroke(); }
    ctx.fillStyle = "#fbbf24"; ctx.fillRect(W * 0.3, H * 0.36, W * 0.4, 5);
  } else if (kind === "lobby") {
    ctx.fillStyle = "#2d261f"; ctx.fillRect(W * 0.08, H * 0.14, W * 0.18, H * 0.26); ctx.fillRect(W * 0.74, H * 0.14, W * 0.18, H * 0.26);
    ctx.fillStyle = "#a8a29e"; ctx.fillRect(W * 0.38, H * 0.3, W * 0.24, H * 0.1);
    ctx.fillStyle = "rgba(186,230,253,.25)"; ctx.fillRect(W * 0.4, H * 0.06, W * 0.2, H * 0.22);
  } else if (kind === "parking") {
    ctx.strokeStyle = "rgba(255,255,255,.55)"; ctx.lineWidth = 2;
    for (let i = 0; i < 7; i++) { ctx.beginPath(); ctx.moveTo(W * (0.08 + i * 0.14), H * 0.42); ctx.lineTo(W * (0.02 + i * 0.16), H * 0.62); ctx.stroke(); }
    const cars = ["#7f1d1d", "#1e3a8a", "#d4d4d8", "#14532d", "#3f3f46"];
    cars.forEach((c, i) => { if (i === 2) return; ctx.fillStyle = c; ctx.beginPath(); ctx.roundRect(W * (0.07 + i * 0.15), H * 0.44, W * 0.11, H * 0.14, 8); ctx.fill(); ctx.fillStyle = "rgba(186,230,253,.35)"; ctx.fillRect(W * (0.09 + i * 0.15), H * 0.46, W * 0.07, H * 0.04); });
    const lg = ctx.createRadialGradient(W * 0.8, H * 0.1, 5, W * 0.8, H * 0.1, W * 0.5); lg.addColorStop(0, "rgba(253,224,71,.25)"); lg.addColorStop(1, "rgba(0,0,0,0)"); ctx.fillStyle = lg; ctx.fillRect(0, 0, W, H);
  } else {
    ctx.fillStyle = "#2b2d31"; for (let i = 0; i < 3; i++) { ctx.fillRect(W * (0.05 + i * 0.08), H * (0.1 + i * 0.03), W * 0.05, H * (0.32 - i * 0.04)); ctx.fillRect(W * (0.9 - i * 0.08), H * (0.1 + i * 0.03), W * 0.05, H * (0.32 - i * 0.04)); }
    ctx.fillStyle = "rgba(255,255,255,.5)"; ctx.fillRect(W * 0.42, H * 0.02, W * 0.16, 6);
  }
  const v = ctx.createRadialGradient(W / 2, H / 2, H * 0.3, W / 2, H / 2, W * 0.75); v.addColorStop(0, "rgba(0,0,0,0)"); v.addColorStop(1, "rgba(0,0,0,.45)");
  ctx.fillStyle = v; ctx.fillRect(0, 0, W, H);
}

export function drawOsd(ctx: CanvasRenderingContext2D, W: number, label: string) {
  const d = new Date();
  const ts = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")} ${d.toLocaleTimeString([], { hour12: false })}`;
  ctx.font = "600 13px ui-monospace, monospace"; ctx.fillStyle = "rgba(255,255,255,.85)";
  ctx.fillText(ts, W - ctx.measureText(ts).width - 10, 20);
  ctx.fillText(label, 10, 20);
}
