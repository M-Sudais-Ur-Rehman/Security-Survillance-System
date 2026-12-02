import { LiveEvent, useLive } from "../lib/live";

export const sevClass = (s: string) => `sev sev-${s}`;

export function describe(e: Pick<LiveEvent, "category" | "event_type" | "data">) {
  const name = (e.data?.name as string) || "";
  return `${e.category}: ${e.event_type}${name ? " (" + name + ")" : ""}`;
}

export default function EventFeed({ onlyAlerts = false }: { onlyAlerts?: boolean }) {
  const events = useLive().events.filter((e) => !onlyAlerts || e.alert);
  return (
    <div className="feed">
      {events.length === 0 && <div className="muted">No events yet.</div>}
      {events.map((e) => (
        <div key={e.id} className={`feed-item ${e.alert ? "is-alert" : ""}`}>
          <span className={sevClass(e.severity)}>{e.severity}</span>
          <div>
            <div>{describe(e)}</div>
            <small className="muted">Device {e.device_id} · {new Date(e.ts.endsWith("Z") || e.ts.includes("+") ? e.ts : e.ts + "Z").toLocaleTimeString()}{e.rule ? ` · rule "${e.rule}"` : ""}</small>
          </div>
        </div>
      ))}
    </div>
  );
}
