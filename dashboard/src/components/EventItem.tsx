import { AlertTriangle, FingerprintPattern, Footprints, MapPin, ScanFace, Users, Activity, Cpu, Link2, Navigation } from "lucide-react";
import { EventRow, fmtTime, timeAgo } from "@/lib/api";
import { cn, sevStyle, titleCase } from "@/lib/utils";
import { SeverityBadge } from "./ui";

export const CATEGORY_ICON: Record<string, typeof Activity> = {
  person: ScanFace, action: Footprints, anomaly: AlertTriangle, interaction: Users, imu: Activity,
  geofence: MapPin, gps: Navigation, fusion: Link2, system: Cpu, identity: FingerprintPattern, reid: FingerprintPattern,
};
export const describe = (e: Pick<EventRow, "type" | "data">) => {
  const d = e.data ?? {};
  const who = d.name ?? d.person_name ?? (d.global_id as string | undefined) ?? (d.identity_a as string | undefined);
  return `${titleCase(e.type)}${who ? ` · ${who}` : ""}`;
};

export default function EventItem({ e, deviceName, onClick, selected, compact }: { e: EventRow & { rule?: string | null }; deviceName?: string; onClick?: () => void; selected?: boolean; compact?: boolean }) {
  const Icon = CATEGORY_ICON[e.category] ?? Activity;
  const s = sevStyle(e.severity);
  return (
    <button onClick={onClick}
      className={cn("group flex w-full items-start gap-3 rounded-lg border px-3 py-2.5 text-left transition",
        selected ? "border-brand/40 bg-brand/5" : "border-transparent hover:border-line hover:bg-white/[.025]",
        e.alert && !e.acknowledged_at && e.severity === "critical" && "bg-rose-500/[.04]")}>
      <div className={cn("mt-0.5 grid h-8 w-8 shrink-0 place-items-center rounded-lg", s.bg, s.text)}><Icon size={16} /></div>
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-2">
          <span className="truncate text-sm font-medium text-slate-100">{describe(e)}</span>
          {e.alert && !e.acknowledged_at && <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-sky-400" />}
        </div>
        <div className="mt-0.5 truncate text-xs text-slate-500">
          {deviceName ?? `Device ${e.device_id}`} · {titleCase(e.category)}
          {e.confidence != null && ` · ${Math.round(e.confidence * 100)}%`}
          {!compact && e.rule && ` · rule "${e.rule}"`}
        </div>
      </div>
      <div className="flex shrink-0 flex-col items-end gap-1">
        <SeverityBadge severity={e.severity} />
        <span className="font-mono text-[10px] text-slate-500" title={fmtTime(e.ts)}>{timeAgo(e.ts)}</span>
      </div>
    </button>
  );
}
