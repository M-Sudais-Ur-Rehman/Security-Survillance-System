// Small design-system primitives (shadcn-style, Tailwind only).
import { ButtonHTMLAttributes, forwardRef, InputHTMLAttributes, ReactNode, SelectHTMLAttributes, TextareaHTMLAttributes, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { AlertOctagon, ArrowDownRight, ArrowUpRight, RefreshCw, X } from "lucide-react";
import { cn, sevStyle, titleCase } from "@/lib/utils";

type Variant = "primary" | "secondary" | "ghost" | "danger" | "outline" | "success";
type Size = "sm" | "md" | "lg" | "icon";
const VARIANTS: Record<Variant, string> = {
  primary: "bg-gradient-to-b from-brand-400 to-brand-500 text-slate-950 hover:brightness-110 shadow-[0_0_20px_-6px_rgba(34,211,238,.7),inset_0_1px_0_rgba(255,255,255,.35)]",
  secondary: "bg-slate-800 text-slate-100 hover:bg-slate-700",
  ghost: "text-slate-300 hover:bg-white/5 hover:text-white",
  danger: "bg-gradient-to-b from-red-500 to-red-600 text-white hover:brightness-110 shadow-[0_0_20px_-8px_rgba(239,68,68,.8),inset_0_1px_0_rgba(255,255,255,.2)]",
  outline: "border border-line-strong text-slate-200 hover:bg-white/5",
  success: "bg-emerald-500/90 text-slate-950 hover:bg-emerald-400",
};
const SIZES: Record<Size, string> = { sm: "h-8 px-3 text-xs gap-1.5", md: "h-9 px-4 text-sm gap-2", lg: "h-11 px-5 text-sm gap-2", icon: "h-9 w-9" };

export const Button = forwardRef<HTMLButtonElement, ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: Size; loading?: boolean }>(
  ({ className, variant = "secondary", size = "md", loading, children, disabled, ...p }, ref) => (
    <button ref={ref} disabled={disabled || loading}
      className={cn("inline-flex select-none items-center justify-center whitespace-nowrap rounded-lg font-medium transition duration-150 active:scale-[.97] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/60 disabled:pointer-events-none disabled:opacity-50", VARIANTS[variant], SIZES[size], className)} {...p}>
      {loading && <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-current border-t-transparent" />}
      {children}
    </button>
  ),
);

export function Card({ className, children, ...p }: { className?: string; children: ReactNode } & React.HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("rounded-xl border border-line bg-gradient-to-b from-bg-panel/90 to-bg-panel/70 shadow-[0_1px_0_rgba(255,255,255,.03)_inset,0_8px_24px_-12px_rgba(0,0,0,.6)] backdrop-blur-sm", className)} {...p}>{children}</div>;
}
export function CardHeader({ title, subtitle, icon, actions, className }: { title: ReactNode; subtitle?: ReactNode; icon?: ReactNode; actions?: ReactNode; className?: string }) {
  return (
    <div className={cn("flex items-center gap-3 border-b border-line px-4 py-3", className)}>
      {icon && <div className="grid h-8 w-8 place-items-center rounded-lg bg-brand/10 text-brand">{icon}</div>}
      <div className="min-w-0 flex-1">
        <div className="truncate text-sm font-semibold text-slate-100">{title}</div>
        {subtitle && <div className="truncate text-xs text-slate-400">{subtitle}</div>}
      </div>
      {actions}
    </div>
  );
}

const field = "w-full rounded-lg border border-line-strong/70 bg-bg-soft px-3 text-sm text-slate-100 placeholder:text-slate-500 transition focus:border-brand/60 focus:outline-none focus:ring-2 focus:ring-brand/20 disabled:opacity-50";
export const Input = forwardRef<HTMLInputElement, InputHTMLAttributes<HTMLInputElement>>(({ className, ...p }, ref) => (
  <input ref={ref} className={cn(field, "h-9", p.type === "file" && "h-auto py-1.5 file:mr-3 file:rounded-md file:border-0 file:bg-slate-700 file:px-3 file:py-1 file:text-xs file:text-slate-100", className)} {...p} />
));
export const Textarea = forwardRef<HTMLTextAreaElement, TextareaHTMLAttributes<HTMLTextAreaElement>>(({ className, ...p }, ref) => (
  <textarea ref={ref} className={cn(field, "py-2", className)} {...p} />
));
export const Select = forwardRef<HTMLSelectElement, SelectHTMLAttributes<HTMLSelectElement>>(({ className, children, ...p }, ref) => (
  <select ref={ref} className={cn(field, "h-9 cursor-pointer pr-8", className)} {...p}>{children}</select>
));
export function Label({ children, hint, className }: { children: ReactNode; hint?: ReactNode; className?: string }) {
  return <label className={cn("mb-1.5 block text-xs font-medium text-slate-400", className)}>{children}{hint && <span className="ml-1 font-normal text-slate-500">{hint}</span>}</label>;
}
export function Field({ label, hint, children, className }: { label: ReactNode; hint?: ReactNode; children: ReactNode; className?: string }) {
  return <div className={className}><Label hint={hint}>{label}</Label>{children}</div>;
}

export function Switch({ checked, onChange, label, disabled }: { checked: boolean; onChange: (v: boolean) => void; label?: ReactNode; disabled?: boolean }) {
  return (
    <label className={cn("inline-flex cursor-pointer items-center gap-2.5 text-sm text-slate-300", disabled && "pointer-events-none opacity-50")}>
      <button type="button" role="switch" aria-checked={checked} onClick={() => onChange(!checked)}
        className={cn("relative h-5 w-9 shrink-0 rounded-full transition", checked ? "bg-brand-500" : "bg-slate-700")}>
        <span className={cn("absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-all", checked ? "left-[18px]" : "left-0.5")} />
      </button>
      {label}
    </label>
  );
}

export function Badge({ children, className, tone = "slate" }: { children: ReactNode; className?: string; tone?: "slate" | "brand" | "green" | "red" | "amber" | "violet" }) {
  const tones = {
    slate: "bg-slate-500/10 text-slate-300 ring-slate-500/25", brand: "bg-brand/10 text-brand ring-brand/30",
    green: "bg-emerald-500/10 text-emerald-300 ring-emerald-500/30", red: "bg-red-500/10 text-red-300 ring-red-500/30",
    amber: "bg-amber-500/10 text-amber-300 ring-amber-500/30", violet: "bg-violet-500/10 text-violet-300 ring-violet-500/30",
  };
  return <span className={cn("inline-flex items-center gap-1 whitespace-nowrap rounded-md px-1.5 py-0.5 text-[11px] font-medium ring-1 ring-inset", tones[tone], className)}>{children}</span>;
}
export function SeverityBadge({ severity, className }: { severity: string; className?: string }) {
  const s = sevStyle(severity);
  return (
    <span className={cn("inline-flex items-center gap-1.5 rounded-md px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide ring-1 ring-inset", s.bg, s.text, s.ring, className)}>
      <span className={cn("h-1.5 w-1.5 rounded-full", s.dot, severity === "critical" && "animate-pulse")} />{severity}
    </span>
  );
}
export function StatusDot({ online, className, pulse = true }: { online: boolean; className?: string; pulse?: boolean }) {
  return (
    <span className={cn("relative inline-flex h-2.5 w-2.5", className)}>
      {online && pulse && <span className="absolute inline-flex h-full w-full animate-pulse-ring rounded-full bg-emerald-400" />}
      <span className={cn("relative inline-flex h-2.5 w-2.5 rounded-full", online ? "bg-emerald-400" : "bg-slate-600")} />
    </span>
  );
}

export function PageHeader({ title, subtitle, actions, icon }: { title: ReactNode; subtitle?: ReactNode; actions?: ReactNode; icon?: ReactNode }) {
  return (
    <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
      <div className="flex items-center gap-3">
        {icon && <div className="grid h-10 w-10 place-items-center rounded-xl border border-brand/20 bg-brand/10 text-brand">{icon}</div>}
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-white">{title}</h1>
          {subtitle && <p className="mt-0.5 text-sm text-slate-400">{subtitle}</p>}
        </div>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

export function EmptyState({ icon, title, children, action, className }: { icon?: ReactNode; title: ReactNode; children?: ReactNode; action?: ReactNode; className?: string }) {
  return (
    <div className={cn("flex flex-col items-center justify-center rounded-xl border border-dashed border-line-strong/60 px-6 py-12 text-center", className)}>
      {icon && <div className="mb-3 grid h-12 w-12 place-items-center rounded-full bg-slate-800/70 text-slate-400">{icon}</div>}
      <div className="text-sm font-semibold text-slate-200">{title}</div>
      {children && <div className="mt-1 max-w-md text-sm text-slate-400">{children}</div>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function Modal({ open, onClose, title, children, footer, wide }: { open: boolean; onClose: () => void; title: ReactNode; children: ReactNode; footer?: ReactNode; wide?: boolean }) {
  useEffect(() => {
    if (!open) return;
    const h = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, [open, onClose]);
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-[1000] flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm animate-fade-in" onMouseDown={onClose}>
      <div role="dialog" aria-modal="true" className={cn("max-h-[90vh] w-full overflow-hidden rounded-2xl border border-line bg-bg-panel shadow-2xl", wide ? "max-w-4xl" : "max-w-lg")} onMouseDown={(e) => e.stopPropagation()}>
        <div className="flex items-center justify-between border-b border-line px-5 py-3.5">
          <h3 className="text-base font-semibold text-white">{title}</h3>
          <button aria-label="Close" onClick={onClose} className="rounded-md p-1 text-slate-400 hover:bg-white/5 hover:text-white"><X size={18} /></button>
        </div>
        <div className="max-h-[calc(90vh-120px)] overflow-y-auto p-5">{children}</div>
        {footer && <div className="flex justify-end gap-2 border-t border-line px-5 py-3">{footer}</div>}
      </div>
    </div>
  );
}

export function Drawer({ open, onClose, title, children, actions }: { open: boolean; onClose: () => void; title: ReactNode; children: ReactNode; actions?: ReactNode }) {
  useEffect(() => {
    if (!open) return;
    const h = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, [open, onClose]);
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-[1000] flex justify-end bg-black/50 backdrop-blur-[2px]" onMouseDown={onClose}>
      <aside role="dialog" aria-modal="true" className="flex h-full w-full max-w-xl flex-col border-l border-line bg-bg-panel shadow-2xl animate-slide-in" onMouseDown={(e) => e.stopPropagation()}>
        <div className="flex items-center gap-3 border-b border-line px-5 py-3.5">
          <div className="min-w-0 flex-1 text-base font-semibold text-white">{title}</div>
          {actions}
          <button aria-label="Close" onClick={onClose} className="rounded-md p-1 text-slate-400 hover:bg-white/5 hover:text-white"><X size={18} /></button>
        </div>
        <div className="flex-1 overflow-y-auto p-5">{children}</div>
      </aside>
    </div>
  );
}

export function Tabs<T extends string>({ value, onChange, tabs, className }: { value: T; onChange: (v: T) => void; tabs: { value: T; label: ReactNode; count?: number }[]; className?: string }) {
  return (
    <div role="tablist" className={cn("inline-flex max-w-full overflow-x-auto rounded-lg border border-line bg-bg-soft p-0.5", className)}>
      {tabs.map((t) => (
        <button key={t.value} role="tab" aria-selected={value === t.value} onClick={() => onChange(t.value)}
          className={cn("inline-flex items-center gap-1.5 whitespace-nowrap rounded-md px-3 py-1.5 text-xs font-medium transition", value === t.value ? "bg-slate-700/80 text-white shadow" : "text-slate-400 hover:text-slate-200")}>
          {t.label}{t.count !== undefined && <span className="rounded bg-black/30 px-1 text-[10px] text-slate-300">{t.count}</span>}
        </button>
      ))}
    </div>
  );
}

/** Number that animates from its previous value (KPI tiles, counters). */
export function CountUp({ value, duration = 700, format = (n: number) => Math.round(n).toLocaleString() }: { value: number; duration?: number; format?: (n: number) => string }) {
  const [shown, setShown] = useState(value);
  const from = useRef(value);
  useEffect(() => {
    const start = performance.now(), a = from.current, b = value;
    if (a === b) return;
    let raf = 0;
    const step = (t: number) => {
      const k = Math.min(1, (t - start) / duration), e = 1 - Math.pow(1 - k, 3);
      setShown(a + (b - a) * e);
      if (k < 1) raf = requestAnimationFrame(step); else from.current = b;
    };
    raf = requestAnimationFrame(step);
    return () => { cancelAnimationFrame(raf); from.current = b; };
  }, [value, duration]);
  return <>{format(shown)}</>;
}

/** Tiny inline trend line. */
export function Sparkline({ data, color = "#22d3ee", height = 32, className }: { data: number[]; color?: string; height?: number; className?: string }) {
  const id = useRef(`sp${Math.random().toString(36).slice(2, 8)}`).current;
  if (data.length < 2) return <div style={{ height }} className={className} />;
  const max = Math.max(1, ...data), w = 100, step = w / (data.length - 1);
  const pts = data.map((v, i) => [i * step, height - 2 - (v / max) * (height - 6)]);
  const line = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${w} ${height}`} preserveAspectRatio="none" className={cn("w-full overflow-visible", className)} style={{ height }} aria-hidden>
      <defs><linearGradient id={id} x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor={color} stopOpacity=".35" /><stop offset="1" stopColor={color} stopOpacity="0" /></linearGradient></defs>
      <path d={`${line} L${w},${height} L0,${height} Z`} fill={`url(#${id})`} />
      <path d={line} fill="none" stroke={color} strokeWidth="1.6" vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
      <circle cx={pts.at(-1)![0]} cy={pts.at(-1)![1]} r="2.2" fill={color} />
    </svg>
  );
}

const STAT_TONES = {
  brand: { chip: "text-brand bg-brand/10", hex: "#22d3ee", bar: "from-brand/70" }, red: { chip: "text-red-400 bg-red-500/10", hex: "#f87171", bar: "from-red-500/80" },
  green: { chip: "text-emerald-400 bg-emerald-500/10", hex: "#34d399", bar: "from-emerald-500/70" }, amber: { chip: "text-amber-400 bg-amber-500/10", hex: "#fbbf24", bar: "from-amber-500/70" },
  violet: { chip: "text-violet-400 bg-violet-500/10", hex: "#a78bfa", bar: "from-violet-500/70" },
};
export function Stat({ label, value, icon, delta, tone = "brand", hint, to, spark, trend, className, style }: {
  label: string; value: ReactNode; icon: ReactNode; delta?: ReactNode; tone?: keyof typeof STAT_TONES; hint?: ReactNode;
  /** makes the tile a link to the page that explains the number */ to?: string; spark?: number[]; trend?: number | null; className?: string; style?: React.CSSProperties;
}) {
  const t = STAT_TONES[tone];
  const body = (
    <>
      <span className={cn("absolute inset-x-0 top-0 h-px bg-gradient-to-r to-transparent", t.bar)} />
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">{label}</div>
          <div className="mt-2 flex items-baseline gap-2 font-mono text-[26px] font-semibold leading-none text-white">
            {typeof value === "number" ? <CountUp value={value} /> : value}
            {trend != null && trend !== 0 && (
              <span className={cn("flex items-center text-[11px] font-medium", trend > 0 ? "text-red-300" : "text-emerald-300")}>
                {trend > 0 ? <ArrowUpRight size={12} /> : <ArrowDownRight size={12} />}{Math.abs(trend)}%
              </span>
            )}
          </div>
          {(delta || hint) && <div className="mt-1.5 truncate text-xs text-slate-400">{delta}{hint}</div>}
        </div>
        <div className={cn("grid h-10 w-10 shrink-0 place-items-center rounded-xl transition group-hover:scale-110", t.chip)}>{icon}</div>
      </div>
      {spark && <Sparkline data={spark} color={t.hex} height={28} className="mt-3 opacity-80 transition group-hover:opacity-100" />}
    </>
  );
  const cls = cn("group relative block overflow-hidden p-4 animate-rise", to && "cursor-pointer transition hover:-translate-y-0.5 hover:border-line-strong hover:shadow-[0_12px_30px_-12px_rgba(0,0,0,.8)]", className);
  return to ? <Link to={to} className={cn("rounded-xl border border-line bg-gradient-to-b from-bg-panel/90 to-bg-panel/70 backdrop-blur-sm", cls)} style={style}>{body}</Link>
    : <Card className={cls} style={style}>{body}</Card>;
}

/** Semi-circular gauge, 0..100. */
export function Gauge({ value, label, sub, color }: { value: number; label: ReactNode; sub?: ReactNode; color: string }) {
  const r = 52, c = Math.PI * r, v = Math.max(0, Math.min(100, value));
  return (
    <div className="mx-auto w-[180px] text-center">
      <div className="relative">
        <svg viewBox="0 0 140 76" className="w-full overflow-visible" aria-hidden>
          <path d="M18,70 A52,52 0 0 1 122,70" fill="none" stroke="#1e293b" strokeWidth="10" strokeLinecap="round" />
          <path d="M18,70 A52,52 0 0 1 122,70" fill="none" stroke={color} strokeWidth="10" strokeLinecap="round"
            strokeDasharray={`${c}`} strokeDashoffset={c - (v / 100) * c} style={{ transition: "stroke-dashoffset .9s cubic-bezier(.2,.7,.2,1), stroke .4s", filter: `drop-shadow(0 0 6px ${color}88)` }} />
        </svg>
        <div className="absolute inset-x-0 bottom-0 font-mono text-2xl font-semibold text-white"><CountUp value={Math.round(v)} /></div>
      </div>
      <div className="mt-1 text-sm font-bold tracking-[.2em]" style={{ color }}>{label}</div>
      {sub && <div className="text-[11px] text-slate-400">{sub}</div>}
    </div>
  );
}

export function Avatar({ name, size = 24, className }: { name?: string | null; size?: number; className?: string }) {
  const hue = [...(name ?? "?")].reduce((h, ch) => (h * 31 + ch.charCodeAt(0)) % 360, 7);
  return (
    <span title={name ?? "Unassigned"} className={cn("inline-grid shrink-0 place-items-center rounded-full font-bold uppercase text-white ring-2 ring-bg-panel", !name && "border border-dashed border-slate-600 bg-transparent text-slate-500 ring-0", className)}
      style={{ width: size, height: size, fontSize: size * 0.4, background: name ? `linear-gradient(135deg,hsl(${hue} 70% 55%),hsl(${(hue + 40) % 360} 70% 40%))` : undefined }}>
      {name ? name.slice(0, 2) : "?"}
    </span>
  );
}

/** Dropdown menu: a trigger plus a floating list of actions. Closes on outside click / Escape. */
export function Menu({ trigger, children, align = "right", className }: { trigger: (open: boolean) => ReactNode; children: (close: () => void) => ReactNode; align?: "left" | "right"; className?: string }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const h = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false); };
    const k = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", h); document.addEventListener("keydown", k);
    return () => { document.removeEventListener("mousedown", h); document.removeEventListener("keydown", k); };
  }, [open]);
  return (
    <div ref={ref} className={cn("relative inline-block", className)} onClick={(e) => e.stopPropagation()}>
      <div onClick={() => setOpen((v) => !v)}>{trigger(open)}</div>
      {open && (
        <div role="menu" className={cn("absolute z-[60] mt-1.5 min-w-[220px] overflow-hidden rounded-xl border border-line bg-bg-panel/95 p-1 shadow-2xl backdrop-blur animate-pop-in", align === "right" ? "right-0 origin-top-right" : "left-0 origin-top-left")}>
          {children(() => setOpen(false))}
        </div>
      )}
    </div>
  );
}
export function MenuItem({ icon, children, onClick, hint, danger, disabled, active }: { icon?: ReactNode; children: ReactNode; onClick: () => void; hint?: ReactNode; danger?: boolean; disabled?: boolean; active?: boolean }) {
  return (
    <button role="menuitem" type="button" disabled={disabled} onClick={onClick}
      className={cn("flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-sm transition disabled:opacity-40", danger ? "text-red-300 hover:bg-red-500/10" : "text-slate-200 hover:bg-white/[.06]", active && "bg-brand/10 text-white")}>
      {icon && <span className="grid w-4 place-items-center text-slate-400">{icon}</span>}
      <span className="min-w-0 flex-1"><span className="block truncate">{children}</span>{hint && <span className="block truncate text-[11px] text-slate-500">{hint}</span>}</span>
    </button>
  );
}
export const MenuLabel = ({ children }: { children: ReactNode }) => <div className="px-2.5 pb-1 pt-2 text-[10px] font-semibold uppercase tracking-[.16em] text-slate-500">{children}</div>;
export const MenuSep = () => <div className="my-1 h-px bg-line" />;

export function Table({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div className={cn("overflow-x-auto rounded-xl border border-line", className)}>
      <table className="w-full text-left text-sm [&_td]:px-4 [&_td]:py-2.5 [&_th]:px-4 [&_th]:py-2.5 [&_th]:text-[11px] [&_th]:font-semibold [&_th]:uppercase [&_th]:tracking-wider [&_th]:text-slate-400 [&_thead]:bg-bg-soft [&_tbody_tr]:border-t [&_tbody_tr]:border-line/70 [&_tbody_tr:hover]:bg-white/[.025]">
        {children}
      </table>
    </div>
  );
}

export function Kbd({ children }: { children: ReactNode }) {
  return <kbd className="rounded border border-line-strong bg-bg-soft px-1.5 py-0.5 font-mono text-[10px] text-slate-400">{children}</kbd>;
}

export const Pill = ({ children }: { children: ReactNode }) => (
  <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">{typeof children === "string" ? titleCase(children) : children}</span>
);

export function Skeleton({ className }: { className?: string }) {
  return <div className={cn("animate-pulse rounded-md bg-slate-800/60", className)} />;
}

export function ErrorState({ message, onRetry, className }: { message: string; onRetry?: () => void; className?: string }) {
  return (
    <div role="alert" className={cn("flex flex-col items-center justify-center rounded-xl border border-red-500/30 bg-red-500/5 px-6 py-10 text-center", className)}>
      <AlertOctagon className="text-red-400" size={26} aria-hidden />
      <div className="mt-2 text-sm font-semibold text-red-200">Couldn't load this data</div>
      <div className="mt-1 max-w-md text-sm text-slate-400">{message}</div>
      {onRetry && <Button size="sm" variant="outline" className="mt-4" onClick={onRetry}><RefreshCw size={13} /> Try again</Button>}
    </div>
  );
}

/** Icon-only button with an accessible name (title doubles as tooltip). */
export function IconButton({ label, className, children, ...p }: ButtonHTMLAttributes<HTMLButtonElement> & { label: string }) {
  return (
    <button type="button" aria-label={label} title={label} className={cn("grid h-8 w-8 place-items-center rounded-md text-slate-400 transition hover:bg-white/5 hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/60", className)} {...p}>
      {children}
    </button>
  );
}
