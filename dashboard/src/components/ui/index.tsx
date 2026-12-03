// Small design-system primitives (shadcn-style, Tailwind only).
import { ButtonHTMLAttributes, forwardRef, InputHTMLAttributes, ReactNode, SelectHTMLAttributes, TextareaHTMLAttributes, useEffect } from "react";
import { AlertOctagon, RefreshCw, X } from "lucide-react";
import { cn, sevStyle, titleCase } from "@/lib/utils";

type Variant = "primary" | "secondary" | "ghost" | "danger" | "outline" | "success";
type Size = "sm" | "md" | "lg" | "icon";
const VARIANTS: Record<Variant, string> = {
  primary: "bg-brand-500 text-slate-950 hover:bg-brand-400 shadow-[0_0_20px_-6px_rgba(34,211,238,.7)]",
  secondary: "bg-slate-800 text-slate-100 hover:bg-slate-700",
  ghost: "text-slate-300 hover:bg-white/5 hover:text-white",
  danger: "bg-red-500/90 text-white hover:bg-red-500",
  outline: "border border-line-strong text-slate-200 hover:bg-white/5",
  success: "bg-emerald-500/90 text-slate-950 hover:bg-emerald-400",
};
const SIZES: Record<Size, string> = { sm: "h-8 px-3 text-xs gap-1.5", md: "h-9 px-4 text-sm gap-2", lg: "h-11 px-5 text-sm gap-2", icon: "h-9 w-9" };

export const Button = forwardRef<HTMLButtonElement, ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: Size; loading?: boolean }>(
  ({ className, variant = "secondary", size = "md", loading, children, disabled, ...p }, ref) => (
    <button ref={ref} disabled={disabled || loading}
      className={cn("inline-flex select-none items-center justify-center whitespace-nowrap rounded-lg font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/60 disabled:pointer-events-none disabled:opacity-50", VARIANTS[variant], SIZES[size], className)} {...p}>
      {loading && <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-current border-t-transparent" />}
      {children}
    </button>
  ),
);

export function Card({ className, children, ...p }: { className?: string; children: ReactNode } & React.HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("rounded-xl border border-line bg-bg-panel/80 backdrop-blur-sm", className)} {...p}>{children}</div>;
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
          className={cn("inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition", value === t.value ? "bg-slate-700/80 text-white shadow" : "text-slate-400 hover:text-slate-200")}>
          {t.label}{t.count !== undefined && <span className="rounded bg-black/30 px-1 text-[10px] text-slate-300">{t.count}</span>}
        </button>
      ))}
    </div>
  );
}

export function Stat({ label, value, icon, delta, tone = "brand", hint }: { label: string; value: ReactNode; icon: ReactNode; delta?: ReactNode; tone?: "brand" | "red" | "green" | "amber" | "violet"; hint?: ReactNode }) {
  const tones = { brand: "text-brand bg-brand/10", red: "text-red-400 bg-red-500/10", green: "text-emerald-400 bg-emerald-500/10", amber: "text-amber-400 bg-amber-500/10", violet: "text-violet-400 bg-violet-500/10" };
  return (
    <Card className="relative overflow-hidden p-4">
      <div className="flex items-start justify-between">
        <div>
          <div className="text-xs font-medium uppercase tracking-wider text-slate-400">{label}</div>
          <div className="mt-2 font-mono text-2xl font-semibold text-white">{value}</div>
          {(delta || hint) && <div className="mt-1 text-xs text-slate-400">{delta}{hint}</div>}
        </div>
        <div className={cn("grid h-10 w-10 place-items-center rounded-xl", tones[tone])}>{icon}</div>
      </div>
    </Card>
  );
}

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
