import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export const cn = (...inputs: ClassValue[]) => twMerge(clsx(inputs));

export const SEVERITIES = ["low", "medium", "high", "critical"] as const;
export const SEV_RANK: Record<string, number> = { low: 0, medium: 1, high: 2, critical: 3 };

export const SEV_STYLE: Record<string, { text: string; bg: string; ring: string; dot: string; hex: string }> = {
  // Calm scale: only "critical" is red. Low is neutral, medium informational blue, high amber.
  low: { text: "text-slate-400", bg: "bg-slate-500/10", ring: "ring-slate-500/25", dot: "bg-slate-400", hex: "#94a3b8" },
  medium: { text: "text-sky-300", bg: "bg-sky-500/10", ring: "ring-sky-500/25", dot: "bg-sky-400", hex: "#38bdf8" },
  high: { text: "text-amber-300", bg: "bg-amber-500/10", ring: "ring-amber-500/30", dot: "bg-amber-400", hex: "#f59e0b" },
  critical: { text: "text-rose-300", bg: "bg-rose-500/10", ring: "ring-rose-500/30", dot: "bg-rose-400", hex: "#f43f5e" },
};
export const sevStyle = (s: string) => SEV_STYLE[s] ?? SEV_STYLE.low;

/** Stable per-device colour for map trails, chart lines and tile accents. */
export const DEVICE_COLORS = ["#22d3ee", "#a78bfa", "#34d399", "#f472b6", "#fbbf24", "#60a5fa", "#fb7185", "#4ade80"];
export const deviceColor = (id: number) => DEVICE_COLORS[(id - 1 + DEVICE_COLORS.length * 10) % DEVICE_COLORS.length];

export const titleCase = (s: string) => s.replace(/[_-]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

/** Fallback label list when the action-learning API isn't deployed yet. */
export const DEFAULT_LABELS = {
  action: ["standing", "walking", "running", "sitting", "kneeling", "lying", "falling", "hands_up", "using_phone", "punching", "kicking", "bending", "waving", "climbing", "loitering"],
  interaction: ["none", "touching", "talking", "handshake", "hugging", "pushing", "fighting", "following", "handing_object"],
};

export function download(filename: string, text: string, type = "text/csv") {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
