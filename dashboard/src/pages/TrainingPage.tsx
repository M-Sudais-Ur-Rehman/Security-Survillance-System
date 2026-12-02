import { useState } from "react";
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BrainCircuit, CheckCircle2, Cpu, Play, RotateCcw } from "lucide-react";
import { toast } from "sonner";
import { DatasetStats, fmtTs, Health, ModelsInfo, post, Task, TrainingStatus } from "@/lib/api";
import { canOperate, useAuth } from "@/lib/auth";
import { useApi, useInterval } from "@/lib/hooks";
import { cn, titleCase } from "@/lib/utils";
import { Badge, Button, Card, CardHeader, EmptyState, PageHeader, Table, Tabs } from "@/components/ui";

const tooltipStyle = { background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8, fontSize: 12 };
const pct = (v?: number) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);

export default function TrainingPage() {
  const { user } = useAuth();
  const [task, setTask] = useState<Task>("action");
  const { data: health } = useApi<Health>("/api/health");
  const { data: dataset, error: dsErr } = useApi<DatasetStats>(`/api/actions/${task}/dataset`, [task]);
  const { data: models, reload: reloadModels } = useApi<ModelsInfo>(`/api/actions/${task}/models`, [task]);
  const { data: status, reload: reloadStatus } = useApi<TrainingStatus>(`/api/actions/${task}/training`, [task]);
  useInterval(() => { reloadStatus(); if (status?.state === "running") reloadModels(); }, status?.state === "running" ? 3000 : 15000);
  const running = status?.state === "running";
  const chart = Object.entries(dataset ?? {}).map(([label, s]) => ({ label: titleCase(label), recorded: s.recorded, confirmed: s.confirmed, corrected: s.corrected, imported: s.imported, pseudo: s.pseudo }));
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
          <Tabs value={task} onChange={setTask} tabs={[{ value: "action", label: "Actions" }, { value: "interaction", label: "Interactions" }]} />
          {canOperate(user) && <Button variant="primary" onClick={retrain} loading={running} disabled={!!dsErr}><Play size={14} /> {running ? "Training…" : "Retrain now"}</Button>}
        </>} />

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
        </Card>
        <Card className="p-4">
          <div className="text-xs uppercase tracking-wider text-slate-400">Samples</div>
          <div className="mt-2 font-mono text-xl font-semibold text-white">{Object.values(dataset ?? {}).reduce((n, s) => n + s.total, 0)}</div>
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
                  <tr key={v.version}>
                    <td className="text-slate-200">v{v.version} <span className="text-xs text-slate-500">{v.arch}</span></td>
                    <td className="text-xs text-slate-400">{fmtTs(v.created_at)}</td>
                    <td className="font-mono">{pct(v.holdout?.macro_f1)}</td><td className="font-mono">{pct(v.holdout?.accuracy)}</td>
                    <td>{models?.active === v.version ? <Badge tone="green"><CheckCircle2 size={11} /> active</Badge> : v.decision ? <Badge>{v.decision}</Badge> : null}</td>
                    <td>{canOperate(user) && models?.active !== v.version && <Button size="sm" variant="ghost" onClick={() => activate(v.version)}>Activate</Button>}</td>
                  </tr>
                ))}
              </tbody>
            </Table>
          </Card>
        </div>
      )}
    </div>
  );
}
