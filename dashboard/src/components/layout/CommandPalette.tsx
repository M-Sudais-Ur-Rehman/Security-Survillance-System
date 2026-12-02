import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { CornerDownLeft, Search, Smartphone } from "lucide-react";
import { useAuth } from "@/lib/auth";
import { useLive } from "@/lib/live";
import { cn } from "@/lib/utils";
import { allowed, NAV } from "./nav";

export default function CommandPalette({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [q, setQ] = useState("");
  const [idx, setIdx] = useState(0);
  const nav = useNavigate();
  const { user } = useAuth();
  const devices = useLive((s) => s.devices);
  const input = useRef<HTMLInputElement>(null);

  const items = useMemo(() => {
    const pages = NAV.flatMap((g) => g.items.filter((i) => allowed(i, user?.role)).map((i) => ({ key: i.to, label: i.label, hint: g.section, icon: i.icon, to: i.to, kw: i.keywords ?? "" })));
    const devs = devices.map((d) => ({ key: `d${d.id}`, label: d.name, hint: "Device · open live view", icon: Smartphone, to: `/live?device=${d.id}`, kw: "device camera" }));
    const all = [...pages, ...devs];
    const s = q.toLowerCase().trim();
    return s ? all.filter((i) => `${i.label} ${i.hint} ${i.kw}`.toLowerCase().includes(s)) : all;
  }, [q, devices, user]);

  useEffect(() => { if (open) { setQ(""); setIdx(0); setTimeout(() => input.current?.focus(), 10); } }, [open]);
  useEffect(() => setIdx(0), [q]);
  if (!open) return null;

  const go = (to: string) => { nav(to); onClose(); };
  return (
    <div className="fixed inset-0 z-[1100] flex items-start justify-center bg-black/60 p-4 pt-[12vh] backdrop-blur-sm" onMouseDown={onClose}>
      <div className="w-full max-w-xl overflow-hidden rounded-2xl border border-line bg-bg-panel shadow-2xl animate-fade-in" onMouseDown={(e) => e.stopPropagation()}>
        <div className="flex items-center gap-3 border-b border-line px-4">
          <Search size={18} className="text-slate-500" />
          <input ref={input} autoFocus value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search pages and devices…"
            onKeyDown={(e) => {
              if (e.key === "ArrowDown") { e.preventDefault(); setIdx((i) => Math.min(i + 1, items.length - 1)); }
              if (e.key === "ArrowUp") { e.preventDefault(); setIdx((i) => Math.max(i - 1, 0)); }
              if (e.key === "Enter" && items[idx]) go(items[idx].to);
              if (e.key === "Escape") onClose();
            }}
            className="h-14 flex-1 bg-transparent text-base text-white placeholder:text-slate-500 focus:outline-none" />
        </div>
        <div className="max-h-80 overflow-y-auto p-2">
          {items.length === 0 && <div className="py-8 text-center text-sm text-slate-500">No matches</div>}
          {items.map((i, n) => (
            <button key={i.key} onMouseEnter={() => setIdx(n)} onClick={() => go(i.to)}
              className={cn("flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left text-sm", n === idx ? "bg-brand/10 text-white" : "text-slate-300")}>
              <i.icon size={17} className={n === idx ? "text-brand" : "text-slate-500"} />
              <span className="flex-1">{i.label}</span>
              <span className="text-xs text-slate-500">{i.hint}</span>
              {n === idx && <CornerDownLeft size={14} className="text-slate-500" />}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
