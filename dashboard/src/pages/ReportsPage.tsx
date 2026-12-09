import { useEffect, useMemo, useState } from "react";
import L from "leaflet";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BarChart3, Clock, Download, FileText, Printer, ShieldAlert, Timer, Video } from "lucide-react";
import { CircleMarker, Tooltip as LTooltip, useMap } from "react-leaflet";
import { fmtDuration, ReportSummary } from "@/lib/api";
import { useApi } from "@/lib/hooks";
import { useLive } from "@/lib/live";
import { cn, download, sevStyle, titleCase } from "@/lib/utils";
import { Button, Card, CardHeader, ErrorState, Field, Input, PageHeader, Select, Skeleton, Stat, Table, Tabs } from "@/components/ui";
import MapView from "@/components/MapView";

const tooltipStyle = { background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8, fontSize: 12 };
const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const RANGES = { "1": "24 hours", "7": "7 days", "30": "30 days", "90": "90 days", custom: "Custom" } as const;
type Range = keyof typeof RANGES;

function Heatmap({ data }: { data: number[][] }) {
  const max = Math.max(1, ...data.flat());
  return (
    <div className="overflow-x-auto">
      <div className="inline-grid min-w-full gap-[3px]" style={{ gridTemplateColumns: "36px repeat(24, minmax(14px, 1fr))" }} role="table" aria-label="Events by weekday and hour">
        <div />
        {Array.from({ length: 24 }, (_, h) => <div key={h} className="text-center font-mono text-[9px] text-slate-500">{h % 3 === 0 ? String(h).padStart(2, "0") : ""}</div>)}
        {data.map((row, d) => (
          <div key={d} className="contents" role="row">
            <div className="pr-2 text-right text-[11px] leading-[18px] text-slate-400">{DAYS[d]}</div>
            {row.map((v, h) => {
              const a = v / max;
              return (
                <div key={h} role="cell" title={`${DAYS[d]} ${String(h).padStart(2, "0")}:00 · ${v} event${v === 1 ? "" : "s"}`}
                  className="h-[18px] rounded-[3px] print:border print:border-slate-300"
                  style={{ background: v ? `rgba(34,211,238,${0.12 + a * 0.85})` : "rgba(148,163,184,.06)" }} />
              );
            })}
          </div>
        ))}
      </div>
      <div className="mt-2 flex items-center justify-end gap-2 text-[10px] text-slate-500">
        less {[0.12, 0.35, 0.6, 0.97].map((o) => <span key={o} className="h-2.5 w-4 rounded-sm" style={{ background: `rgba(34,211,238,${o})` }} />)} more
      </div>
    </div>
  );
}

export default function ReportsPage() {
  const devices = useLive((s) => s.devices);
  const [range, setRange] = useState<Range>("7");
  const [custom, setCustom] = useState({ since: "", until: "" });
  const [device, setDevice] = useState("");
  const query = useMemo(() => {
    const p = new URLSearchParams({ tz_offset_min: String(-new Date().getTimezoneOffset()) });
    if (range === "custom") {
      if (custom.since) p.set("since", new Date(custom.since).toISOString());
      if (custom.until) p.set("until", new Date(custom.until).toISOString());
    } else p.set("since", new Date(Date.now() - +range * 86400e3).toISOString());
    if (device) p.set("device_id", device);
    return p.toString();
  }, [range, custom, device]);
  const { data, loading, error, reload } = useApi<ReportSummary>(`/api/reports/summary?${query}`);
  const t = data?.totals;
  const sevTotal = Object.values(data?.by_severity ?? {}).reduce((a, b) => a + b, 0);
  const periodLabel = range === "custom" ? `${custom.since || "…"} → ${custom.until || "now"}` : `Last ${RANGES[range]}`;

  function exportCsv() {
    if (!data) return;
    const lines = [
      `Report,${periodLabel}`, `Generated,${new Date().toLocaleString()}`, "",
      "Totals", ...Object.entries(data.totals).map(([k, v]) => `${k},${v ?? ""}`), "",
      "Day,Events,Alerts", ...data.by_day.map((d) => `${d.day},${d.events},${d.alerts}`), "",
      "Device,Events,Alerts,Acknowledged,Critical", ...data.by_device.map((d) => `"${d.name}",${d.events},${d.alerts},${d.acked},${d.critical}`), "",
      "Category,Type,Count", ...data.by_type.map((x) => `${x.category},${x.type},${x.count}`), "",
      "Weekday,Hour,Events", ...data.heatmap.flatMap((row, d) => row.map((v, h) => `${DAYS[d]},${h},${v}`)),
    ];
    download(`security_report_${new Date().toISOString().slice(0, 10)}.csv`, lines.join("\n"));
  }

  return (
    <div className="p-4 lg:p-6 print:p-0">
      <PageHeader title="Reports & Analytics" subtitle={`${periodLabel}${device ? ` · ${devices.find((d) => String(d.id) === device)?.name}` : " · all devices"}`} icon={<BarChart3 size={20} />}
        actions={<div className="flex flex-wrap gap-2 print:hidden">
          <Button variant="outline" size="sm" onClick={exportCsv} disabled={!data}><Download size={14} /> CSV</Button>
          <Button variant="primary" size="sm" onClick={() => window.print()} disabled={!data}><Printer size={14} /> Print / PDF</Button>
        </div>} />
      <div className="hidden print:mb-4 print:block print:text-xs print:text-slate-600">Sentinel Security Command Center · generated {new Date().toLocaleString()}</div>

      <Card className="mb-5 flex flex-wrap items-end gap-3 p-3 print:hidden">
        <Tabs value={range} onChange={setRange} tabs={(Object.keys(RANGES) as Range[]).map((k) => ({ value: k, label: RANGES[k] }))} />
        {range === "custom" && <>
          <Field label="From" className="w-52"><Input type="datetime-local" value={custom.since} onChange={(e) => setCustom({ ...custom, since: e.target.value })} /></Field>
          <Field label="To" className="w-52"><Input type="datetime-local" value={custom.until} onChange={(e) => setCustom({ ...custom, until: e.target.value })} /></Field>
        </>}
        <Field label="Device" className="w-48"><Select value={device} onChange={(e) => setDevice(e.target.value)}><option value="">All devices</option>{devices.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</Select></Field>
      </Card>

      {error ? <ErrorState message={error} onRetry={reload} /> : (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-4 xl:grid-cols-5 print:grid-cols-5">
            {loading && !data ? Array.from({ length: 5 }, (_, i) => <Skeleton key={i} className="h-[104px] rounded-xl" />) : <>
              <Stat label="Events" value={t?.events ?? 0} icon={<BarChart3 size={19} />} tone="violet" hint={`${Object.keys(data?.by_category ?? {}).length} categories`} />
              <Stat label="Alerts" value={t?.alerts ?? 0} icon={<ShieldAlert size={19} />} tone="red" hint={`${data?.by_severity?.critical ?? 0} critical`} />
              <Stat label="Acknowledged" value={t?.ack_rate != null ? `${Math.round(t.ack_rate * 100)}%` : "—"} icon={<Clock size={19} />} tone="green" hint={`${t?.acknowledged ?? 0} of ${t?.alerts ?? 0}`} />
              <Stat label="Mean time to ack" value={fmtDuration(t?.mtta_seconds)} icon={<Timer size={19} />} tone="amber" hint={`median ${fmtDuration(t?.median_tta_seconds)}`} />
              <Stat label="Footage" value={fmtDuration(t?.recorded_seconds)} icon={<Video size={19} />} tone="brand" hint={`${t?.recordings ?? 0} clips`} />
            </>}
          </div>
          {data && (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3 print:grid-cols-3">
              <Stat label="Resolved" value={t?.resolved ?? 0} icon={<ShieldAlert size={19} />} tone="green" hint={`${t?.alerts ? Math.round(((t?.resolved ?? 0) / t.alerts) * 100) : 0}% of alerts closed`} />
              <Stat label="Mean time to resolve" value={fmtDuration(t?.mttr_seconds)} icon={<Timer size={19} />} tone="violet" hint="from detection to closed case" />
              <Stat label="False-alarm rate" value={t?.false_alarm_rate != null ? `${Math.round(t.false_alarm_rate * 100)}%` : "—"} icon={<Clock size={19} />} tone={(t?.false_alarm_rate ?? 0) > 0.3 ? "red" : "amber"}
                hint={`${t?.false_alarms ?? 0} closed as false alarm`} />
            </div>
          )}

          <div className="grid gap-5 xl:grid-cols-3 print:grid-cols-1">
            <Card className="xl:col-span-2 print:break-inside-avoid">
              <CardHeader title="Daily trend" subtitle="Events and alerts per day" />
              <div className="h-64 p-3">
                <ResponsiveContainer>
                  <BarChart data={data?.by_day ?? []} margin={{ left: -18, right: 8, top: 8 }}>
                    <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="day" tickFormatter={(d) => d.slice(5)} tick={{ fill: "#64748b", fontSize: 10 }} stroke="#1e293b" minTickGap={20} />
                    <YAxis tick={{ fill: "#64748b", fontSize: 10 }} stroke="#1e293b" allowDecimals={false} />
                    <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "rgba(255,255,255,.03)" }} />
                    <Bar dataKey="events" stackId="a" fill="#22d3ee" fillOpacity={0.75} name="Events" isAnimationActive={false} />
                    <Bar dataKey="alerts" stackId="a" fill="#ef4444" radius={[3, 3, 0, 0]} name="Alerts" isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
            <Card className="print:break-inside-avoid">
              <CardHeader title="Alerts by severity" subtitle={`${sevTotal} alerts`} />
              <div className="space-y-3 p-4">
                {["critical", "high", "medium", "low"].map((s) => {
                  const n = data?.by_severity?.[s] ?? 0;
                  return (
                    <div key={s}>
                      <div className="mb-1 flex justify-between text-xs"><span className={sevStyle(s).text}>{titleCase(s)}</span><span className="font-mono text-slate-400">{n}</span></div>
                      <div className="h-2 overflow-hidden rounded bg-slate-800"><div className="h-full rounded" style={{ width: `${sevTotal ? (n / sevTotal) * 100 : 0}%`, background: sevStyle(s).hex }} /></div>
                    </div>
                  );
                })}
              </div>
            </Card>
          </div>

          <Card className="print:break-inside-avoid">
            <CardHeader title="When things happen" subtitle="Events by weekday and hour (your local time). Use it to plan patrols and staffing." />
            <div className="p-4">{data ? <Heatmap data={data.heatmap} /> : <Skeleton className="h-40" />}</div>
          </Card>

          <div className="grid gap-5 xl:grid-cols-2 print:grid-cols-1">
            <Card className="print:break-inside-avoid">
              <CardHeader title="Top event types" />
              <div className="h-72 p-3">
                <ResponsiveContainer>
                  <BarChart data={(data?.by_type ?? []).map((x) => ({ ...x, label: titleCase(x.type) }))} layout="vertical" margin={{ left: 10, right: 16 }}>
                    <XAxis type="number" tick={{ fill: "#64748b", fontSize: 10 }} stroke="#1e293b" allowDecimals={false} />
                    <YAxis type="category" dataKey="label" width={110} tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="#1e293b" />
                    <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "rgba(255,255,255,.03)" }} />
                    <Bar dataKey="count" fill="#a78bfa" radius={[0, 4, 4, 0]} name="Events" isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
            <Card className="overflow-hidden print:hidden">
              <CardHeader title="Where things happen" subtitle={`${data?.points.length ?? 0} geotagged events · brighter = more`} />
              <div className="h-72">
                <MapView devices={[]} online={new Set()} gps={{}} fit={false} fences={[]}>
                  {data?.points.map(([lat, lon, sev, alert], i) => (
                    <CircleMarker key={i} center={[lat, lon]} radius={alert ? 14 : 10} pathOptions={{ stroke: false, fillColor: alert ? sevStyle(sev).hex : "#22d3ee", fillOpacity: 0.16 }}>
                      <LTooltip>{titleCase(sev)}{alert ? " alert" : " event"}</LTooltip>
                    </CircleMarker>
                  ))}
                  {data?.points[0] && <FitPoints pts={data.points} />}
                </MapView>
              </div>
            </Card>
          </div>

          <Card className="print:break-inside-avoid">
            <CardHeader icon={<FileText size={16} />} title="By device" subtitle="Load and response per unit" />
            <Table className="rounded-none border-0">
              <thead><tr><th>Device</th><th className="text-right">Events</th><th className="text-right">Alerts</th><th className="text-right">Critical</th><th className="text-right">Ack rate</th><th className="print:hidden" /></tr></thead>
              <tbody>
                {(data?.by_device ?? []).map((d) => (
                  <tr key={String(d.device_id)}>
                    <td className="text-slate-100">{d.name}</td>
                    <td className="text-right font-mono">{d.events}</td><td className="text-right font-mono">{d.alerts}</td>
                    <td className={cn("text-right font-mono", d.critical && "text-red-300")}>{d.critical}</td>
                    <td className="text-right font-mono">{d.alerts ? `${Math.round((d.acked / d.alerts) * 100)}%` : "—"}</td>
                    <td className="text-right print:hidden">{d.device_id != null && <Link className="text-xs text-brand hover:underline" to={`/alerts?status=alerts`}>View alerts</Link>}</td>
                  </tr>
                ))}
                {data && !data.by_device.length && <tr><td colSpan={6} className="py-8 text-center text-slate-500">No events in this period.</td></tr>}
              </tbody>
            </Table>
          </Card>
        </div>
      )}
    </div>
  );
}

function FitPoints({ pts }: { pts: [number, number, string, boolean][] }) {
  const map = useMap();
  useEffect(() => { map.fitBounds(L.latLngBounds(pts.map((p) => [p[0], p[1]] as [number, number])), { padding: [30, 30], maxZoom: 18 }); }, [pts.length]); // eslint-disable-line react-hooks/exhaustive-deps
  return null;
}
