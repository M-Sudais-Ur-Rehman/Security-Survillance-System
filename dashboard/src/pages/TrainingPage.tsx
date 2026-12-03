import { Fragment, useEffect, useRef, useState } from "react";
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BrainCircuit, CheckCircle2, ChevronDown, ChevronRight, Cpu, Play, RotateCcw } from "lucide-react";
import { toast } from "sonner";
import { DatasetStats, fmtTs, Health, ModelsInfo, post, Task, timeAgo, TrainingStatus } from "@/lib/api";
import { canOperate, useAuth } from "@/lib/auth";
import { useApi, useInterval } from "@/lib/hooks";
import { cn, titleCase } from "@/lib/utils";
import { Badge, Button, Card, CardHeader, EmptyState, PageHeader, Table, Tabs } from "@/components/ui";

const tooltipStyle = { background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8, fontSize: 12 };
const pct = (v?: number) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);

export default function TrainingPage() {
  const { user } = useAuth();
  const [task, setTask] = useState<Task | "har">("action");
  const { data: health } = useApi<Health>("/api/health");
  const vision = task !== "har";
  const { data: dataset, error: dsErr } = useApi<DatasetStats>(vision ? `/api/actions/${task}/dataset` : null, [task]);
  const { data: models, reload: reloadModels } = useApi<ModelsInfo>(vision ? `/api/actions/${task}/models` : null, [task]);
  const { data: status, reload: reloadStatus } = useApi<TrainingStatus>(vision ? `/api/actions/${task}/training` : null, [task]);
  useInterval(() => { reloadStatus(); if (status?.state === "running") reloadModels(); }, status?.state === "running" ? 3000 : 15000);
  const running = status?.state === "running";
  // Announce the outcome when a run finishes while the page is open (promoted, or kept the old model and why)
  const wasRunning = useRef(false);
  useEffect(() => {
    if (wasRunning.current && status?.state === "idle") {
      const r = status.last_result;
      if (r) (r.ok ? (r.promoted ? toast.success : toast.info) : toast.error)(r.ok ? (r.promoted ? `Model v${r.version} is now live` : `Kept the current model: ${r.message ?? "the new one was not better"}`) : `Training failed: ${r.message ?? "unknown error"}`);
      reloadModels();
    }
    wasRunning.current = status?.state === "running";
  }, [status?.state]); // eslint-disable-line react-hooks/exhaustive-deps
  const [open, setOpen] = useState<number | null>(null);
  // Classes with no samples come back as {}, and new sample sources may appear: default to 0 and
  // put unknown sources in "other" so the chart and totals never show NaN.
  const KNOWN = ["recorded", "confirmed", "corrected", "imported", "pseudo"] as const;
  const chart = Object.entries(dataset ?? {}).map(([label, raw]) => {
    const s = (raw ?? {}) as Record<string, number>;
    const row: Record<string, number | string> = { label: titleCase(label) };
    for (const k of KNOWN) row[k] = s[k] ?? 0;
    row.other = Object.entries(s).filter(([k]) => !(KNOWN as readonly string[]).includes(k) && k !== "total" && k !== "holdout").reduce((n, [, v]) => n + (v || 0), 0);
    return row;
  });
  const totalSamples = Object.values(dataset ?? {}).reduce((n, s) => n + ((s as { total?: number })?.total ?? 0), 0);
  const active = models?.versions.find((v) => v.version === models.active);

  async function retrain() {
    try { const r = await post<{ started: boolean }>(`/api/actions/${task}/retrain`); toast[r.started ? "success" : "info"](r.started ? "Retraining started" : "A training run is already in progress"); reloadStatus(); }
    catch (e) { toast.error((e as Error).message); }
  }
  async function activate(v: number) {
    try { await post(`/api/actions/${task}/models/${v}/activate`); toast.success(v === 0 ? "Rolled back to rule-based detector" : `Model v${v} activated`); reloadModels(); }
    catch (e) { toast.error((e as Error).message); }
  }

  return (
    <div className="p-4 lg:p-6">
      <PageHeader title="AI Models" subtitle="Action recognition models, training data and the human-in-the-loop retraining cycle" icon={<BrainCircuit size={20} />}
        actions={<>
          <Tabs value={task} onChange={setTask} tabs={[{ value: "action", label: "Actions" }, { value: "interaction", label: "Interactions" }, { value: "har", label: "Wearable HAR" }]} />
          {canOperate(user) && vision && <Button variant="primary" onClick={retrain} loading={running} disabled={!!dsErr}><Play size={14} /> {running ? "Training…" : "Retrain now"}</Button>}
        </>} />

      {!vision ? <HarPanel /> : <>
      <div className="mb-5 grid gap-4 md:grid-cols-2 xl:grid-cols-4">
        <Card className="p-4">
          <div className="text-xs uppercase tracking-wider text-slate-400">Active model</div>
          <div className="mt-2 text-xl font-semibold text-white">{models ? (models.active === 0 ? "Rule-based" : `v${models.active}`) : "—"}</div>
          <div className="text-xs text-slate-500">{active ? `${active.arch} · F1 ${pct(active.holdout?.macro_f1)}` : "heuristic pose rules"}</div>
        </Card>
        <Card className="p-4">
          <div className="text-xs uppercase tracking-wider text-slate-400">Training</div>
          <div className={cn("mt-2 text-xl font-semibold", running ? "text-brand" : "text-white")}>{status ? titleCase(status.state) : "—"}</div>
          <div className="truncate text-xs text-slate-500">{status?.step ?? (status?.new_labels != null ? `${status.new_labels} new labels · auto after ${status.auto_retrain_after ?? "—"}` : "")}</div>
          {!running && status?.last_result && (
            <div title={status.last_result.message} className={cn("mt-1 truncate text-xs", !status.last_result.ok ? "text-red-300" : status.last_result.promoted ? "text-emerald-300" : "text-amber-200")}>
              Last run{status.last_result.finished_at ? ` ${timeAgo(status.last_result.finished_at)}` : ""}: {status.last_result.ok ? (status.last_result.promoted ? `v${status.last_result.version} promoted` : `v${status.last_result.version ?? "?"} not promoted, current model kept`) : "failed"}
            </div>
          )}
        </Card>
        <Card className="p-4">
          <div className="text-xs uppercase tracking-wider text-slate-400">Samples</div>
          <div className="mt-2 font-mono text-xl font-semibold text-white">{totalSamples}</div>
          <div className="text-xs text-slate-500">{Object.keys(dataset ?? {}).length} classes</div>
        </Card>
        <Card className="p-4">
          <div className="text-xs uppercase tracking-wider text-slate-400">Inference engine</div>
          <div className="mt-2 flex flex-wrap gap-1.5">
            <Badge tone={health?.ml_enabled ? "green" : "red"}><Cpu size={11} /> ML {health?.ml_enabled ? "on" : "off"}</Badge>
            <Badge tone={health?.yolo_installed ? "green" : "amber"}>YOLO pose</Badge>
            <Badge tone={health?.face_models ? "green" : "amber"}>Face models</Badge>
          </div>
        </Card>
      </div>

      {dsErr ? (
        <EmptyState icon={<BrainCircuit size={22} />} title="Learning loop not installed on this server">
          The retraining endpoints ship with the action-learning update. Once deployed, dataset statistics, model versions and rollbacks appear here.
        </EmptyState>
      ) : (
        <div className="grid gap-5 xl:grid-cols-2">
          <Card>
            <CardHeader title="Training data by class" subtitle="Where each labelled sample came from" />
            <div className="h-72 p-3">
              <ResponsiveContainer>
                <BarChart data={chart} layout="vertical" margin={{ left: 20, right: 10 }}>
                  <XAxis type="number" tick={{ fill: "#64748b", fontSize: 10 }} stroke="#1e293b" />
                  <YAxis type="category" dataKey="label" tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="#1e293b" width={90} />
                  <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "rgba(255,255,255,.03)" }} />
                  <Bar dataKey="imported" stackId="a" fill="#475569" name="Public dataset" />
                  <Bar dataKey="other" stackId="a" fill="#334155" name="Other" />
                  <Bar dataKey="recorded" stackId="a" fill="#22d3ee" name="Recorded" />
                  <Bar dataKey="confirmed" stackId="a" fill="#34d399" name="Confirmed" />
                  <Bar dataKey="corrected" stackId="a" fill="#a78bfa" name="Corrected" />
                  <Bar dataKey="pseudo" stackId="a" fill="#fbbf24" name="Pseudo-labelled" radius={[0, 3, 3, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
          <Card>
            <CardHeader title="Model versions" subtitle="Promoted only if they beat the active model on the holdout set" />
            <Table className="rounded-none border-0">
              <thead><tr><th>Version</th><th>Created</th><th>Macro F1</th><th>Accuracy</th><th>Decision</th><th /></tr></thead>
              <tbody>
                <tr><td className="text-slate-200">Rules (v0)</td><td className="text-slate-500">built-in</td><td>—</td><td>—</td><td>{models?.active === 0 && <Badge tone="green"><CheckCircle2 size={11} /> active</Badge>}</td>
                  <td>{canOperate(user) && models?.active !== 0 && <Button size="sm" variant="ghost" onClick={() => activate(0)}><RotateCcw size={13} /> Use</Button>}</td></tr>
                {[...(models?.versions ?? [])].reverse().map((v) => (
                  <Fragment key={v.version}>
                  <tr>
                    <td className="text-slate-200">
                      <button className="inline-flex items-center gap-1" aria-expanded={open === v.version} onClick={() => setOpen(open === v.version ? null : v.version)}>
                        {open === v.version ? <ChevronDown size={13} /> : <ChevronRight size={13} />}v{v.version}</button> <span className="text-xs text-slate-500">{v.arch}{v.n_train ? ` · ${v.n_train} samples` : ""}</span></td>
                    <td className="text-xs text-slate-400">{fmtTs(v.created_at)}</td>
                    <td className="font-mono">{pct(v.holdout?.macro_f1)}</td><td className="font-mono">{pct(v.holdout?.accuracy)}</td>
                    <td>{models?.active === v.version ? <Badge tone="green"><CheckCircle2 size={11} /> active</Badge> : v.decision ? <Badge>{v.decision}</Badge> : null}</td>
                    <td>{canOperate(user) && models?.active !== v.version && <Button size="sm" variant="ghost" onClick={() => activate(v.version)}>Activate</Button>}</td>
                  </tr>
                  {open === v.version && (
                    <tr><td colSpan={6} className="bg-bg-soft/60">
                      <div className="mb-1 text-[11px] uppercase tracking-wider text-slate-500">Per-class F1 on the holdout set</div>
                      {/* one column: the versions table is already wide on laptops */}
                      <div className="grid max-w-md gap-y-1">
                        {Object.entries(v.holdout?.per_class ?? {}).sort((a, b) => (b[1] as number) - (a[1] as number)).map(([k, f1]) => {
                          const val = typeof f1 === "number" ? f1 : (f1 as { f1?: number })?.f1 ?? 0;
                          return (
                            <div key={k} className="flex items-center gap-2 text-xs">
                              <span className="w-24 truncate text-slate-300">{titleCase(k)}</span>
                              <div className="h-1.5 flex-1 overflow-hidden rounded bg-slate-800"><div className={cn("h-full rounded", val < 0.6 ? "bg-red-400" : val < 0.8 ? "bg-amber-400" : "bg-emerald-400")} style={{ width: `${val * 100}%` }} /></div>
                              <span className="w-10 text-right font-mono text-slate-400">{pct(val)}</span>
                            </div>
                          );
                        })}
                        {!Object.keys(v.holdout?.per_class ?? {}).length && <span className="text-xs text-slate-500">No per-class metrics recorded for this version.</span>}
                      </div>
                    </td></tr>
                  )}
                  </Fragment>
                ))}
              </tbody>
            </Table>
          </Card>
        </div>
      )}
      </>}
    </div>
  );
}

interface HarModels { har: { backend: string; labels: string[]; meta?: Record<string, unknown> | null; path: string }; onnxruntime_providers?: string[]; ml_device?: string }
interface HarDataset { labels: string[]; totals: { label: string; recordings: number; seconds: number }[]; recordings: { id: number; device_id: number | null; label: string; started_at: string; seconds: number; source: string }[] }

function HarPanel() {
  const { data: m, error } = useApi<HarModels>("/api/sensors/models");
  const { data: ds } = useApi<HarDataset>("/api/sensors/dataset");
  if (error) return <EmptyState icon={<BrainCircuit size={22} />} title="Wearable activity model not installed on this server">The HAR model ships with the sensor-fusion update. Once it is deployed, its status and training data appear here.</EmptyState>;
  const chart = (ds?.totals ?? []).map((t) => ({ label: titleCase(t.label), seconds: t.seconds, recordings: t.recordings }));
  return (
    <div className="space-y-5">
      <div className="grid gap-4 md:grid-cols-3">
        <Card className="p-4"><div className="text-xs uppercase tracking-wider text-slate-400">Backend</div><div className="mt-2 text-xl font-semibold text-white">{m ? (m.har.backend === "onnx" ? "ONNX model" : "Heuristic rules") : "—"}</div><div className="truncate text-xs text-slate-500">{m?.har.path}</div></Card>
        <Card className="p-4"><div className="text-xs uppercase tracking-wider text-slate-400">Compute</div><div className="mt-2 text-xl font-semibold text-white">{m?.ml_device ?? "—"}</div><div className="truncate text-xs text-slate-500">{m?.onnxruntime_providers?.join(", ")}</div></Card>
        <Card className="p-4"><div className="text-xs uppercase tracking-wider text-slate-400">Labelled data</div><div className="mt-2 font-mono text-xl font-semibold text-white">{Math.round((ds?.totals ?? []).reduce((n, t) => n + t.seconds, 0))} s</div><div className="text-xs text-slate-500">{(ds?.totals ?? []).reduce((n, t) => n + t.recordings, 0)} recordings · {m?.har.labels.length ?? 0} classes</div></Card>
      </div>
      <div className="grid gap-5 xl:grid-cols-2">
        <Card>
          <CardHeader title="Seconds of labelled motion per activity" subtitle="Label more on the Wearables page or by reviewing wearable alerts" />
          <div className="h-72 p-3">
            <ResponsiveContainer>
              <BarChart data={chart} layout="vertical" margin={{ left: 20, right: 10 }}>
                <XAxis type="number" tick={{ fill: "#64748b", fontSize: 10 }} stroke="#1e293b" />
                <YAxis type="category" dataKey="label" tick={{ fill: "#94a3b8", fontSize: 11 }} stroke="#1e293b" width={90} />
                <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "rgba(255,255,255,.03)" }} />
                <Bar dataKey="seconds" fill="#34d399" radius={[0, 4, 4, 0]} name="Seconds" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card>
          <CardHeader title="Recent samples" />
          <Table className="rounded-none border-0">
            <thead><tr><th>When</th><th>Label</th><th>Length</th><th>Source</th></tr></thead>
            <tbody>{(ds?.recordings ?? []).slice(0, 12).map((r) => <tr key={r.id}><td className="text-xs text-slate-400">{fmtTs(r.started_at)}</td><td>{titleCase(r.label)}</td><td className="font-mono">{r.seconds.toFixed(1)}s</td><td><Badge>{r.source}</Badge></td></tr>)}
              {!ds?.recordings?.length && <tr><td colSpan={4} className="py-6 text-center text-slate-500">No samples yet.</td></tr>}</tbody>
          </Table>
        </Card>
      </div>
    </div>
  );
}
