// Model training: dataset per label, model versions with holdout scores, retrain, activate / roll back,
// and a recording tool that captures labelled keypoint windows from a live phone.
import { Fragment, useEffect, useState } from "react";
import VideoTile from "../components/VideoTile";
import { api, DatasetStats, Device, fmtTs, ModelsInfo, Task, TrainingStatus } from "../lib/api";
import { canOperate, useAuth } from "../lib/auth";
import { LabelingStatus, useLive } from "../lib/live";

const SOURCES = ["recorded", "confirmed", "corrected", "imported", "pseudo"];
const pct = (x: number | null | undefined) => (x == null ? "-" : `${Math.round(x * 100)}%`);

export default function TrainingPage() {
  const { user } = useAuth();
  const op = canOperate(user);
  const [task, setTask] = useState<Task>("action");
  const [labels, setLabels] = useState<Record<string, string[]>>({});
  const [stats, setStats] = useState<DatasetStats>({});
  const [models, setModels] = useState<ModelsInfo | null>(null);
  const [status, setStatus] = useState<TrainingStatus | null>(null);
  const [open, setOpen] = useState<number | null>(null);
  const [msg, setMsg] = useState("");

  const load = () => {
    api<DatasetStats>(`/api/actions/${task}/dataset`).then(setStats);
    api<ModelsInfo>(`/api/actions/${task}/models`).then(setModels);
    api<TrainingStatus>(`/api/actions/${task}/training`).then(setStatus);
  };
  useEffect(() => { api<Record<string, string[]>>("/api/actions/labels").then(setLabels); }, []);
  useEffect(load, [task]);
  useEffect(() => { // poll while a run is in progress
    if (status?.state !== "running") return;
    const t = window.setTimeout(load, 2000);
    return () => clearTimeout(t);
  }, [status]);

  async function retrain() {
    const r = await api<{ started: boolean; message: string | null }>(`/api/actions/${task}/retrain`, { method: "POST" });
    setMsg(r.started ? "Training started…" : r.message || "");
    load();
  }
  async function activate(v: number) {
    await api(`/api/actions/${task}/models/${v}/activate`, { method: "POST" });
    setMsg(v === 0 ? "Switched back to the rule-based detector." : `Version ${v} is now live.`);
    load();
  }

  const rows = Object.entries(stats);
  return (
    <div className="page">
      <h2>Model training</h2>
      <div className="filters">
        {(["action", "interaction"] as Task[]).map((t) => (
          <button key={t} className={t === task ? "" : "secondary"} onClick={() => setTask(t)}>
            {t === "action" ? "Activities (per person)" : "Interactions (pairs)"}
          </button>
        ))}
        <span className="muted">Live model: <b>{models ? (models.active ? `v${models.active}` : "rules") : "…"}</b></span>
      </div>

      <div className="split">
        <div className="card">
          <div className="filters">
            <h3 style={{ margin: 0 }}>Training data</h3>
            {status && <span className="muted">{status.new_labels} new labels since last training · auto-retrain every {status.auto_retrain_after || "∞"}</span>}
            {op && <button style={{ marginLeft: "auto" }} disabled={status?.state === "running"} onClick={retrain}>
              {status?.state === "running" ? `Training: ${status.step || "…"}` : "Retrain now"}</button>}
          </div>
          {msg && <div className="muted">{msg}</div>}
          {status?.last_result && status.state === "idle" && (
            <div className={status.last_result.promoted ? "ok-text" : "muted"}>
              Last run: {status.last_result.version ? `v${status.last_result.version} ` : ""}{status.last_result.promoted ? "promoted" : "not promoted"}: {status.last_result.message}
            </div>
          )}
          <table>
            <thead><tr><th>Label</th>{SOURCES.map((s) => <th key={s}>{s}</th>)}<th>holdout</th><th>total</th></tr></thead>
            <tbody>
              {rows.map(([label, c]) => (
                <tr key={label} className={(c.total || 0) - (c.holdout || 0) < 5 ? "warn" : ""}>
                  <td>{label}</td>{SOURCES.map((s) => <td key={s}>{c[s] || 0}</td>)}<td>{c.holdout || 0}</td><td><b>{c.total || 0}</b></td>
                </tr>
              ))}
            </tbody>
          </table>
          <small className="muted">Labels need 5+ training samples to be learned. About 1 in 5 recording sessions / reviewed events is kept aside as the holdout test set.</small>
        </div>
        {op && <Recorder task={task} labels={labels[task] || []} onDone={load} />}
      </div>

      <div className="card">
        <h3>Model versions</h3>
        <table>
          <thead><tr><th>Version</th><th>Model</th><th>Trained</th><th>Samples</th><th>Holdout F1</th><th>Accuracy</th><th>vs. previous</th><th>Decision</th><th></th></tr></thead>
          <tbody>
            <tr className={models?.active === 0 ? "sel" : ""}>
              <td>v0</td><td>rules</td><td colSpan={6} className="muted">Original hand-written rules (fallback)</td>
              <td>{models?.active === 0 ? <b>live</b> : op && <button onClick={() => activate(0)}>Activate</button>}</td>
            </tr>
            {models?.versions.map((v) => (
              <Fragment key={v.version}>
                <tr className={models.active === v.version ? "sel" : ""} onClick={() => setOpen(open === v.version ? null : v.version)}>
                  <td>v{v.version}</td><td>{v.arch}{v.train_info?.device ? ` · ${v.train_info.device}` : ""}</td><td>{fmtTs(v.created_at)}</td>
                  <td>{v.n_train}{v.n_pseudo ? ` (+${v.n_pseudo} pseudo)` : ""}</td>
                  <td><b>{pct(v.holdout?.macro_f1)}</b></td><td>{pct(v.holdout?.accuracy)}</td>
                  <td className="muted">v{v.compared_to?.version}: {pct(v.compared_to?.holdout?.macro_f1)}</td>
                  <td>{v.promoted ? "promoted" : <span className="muted">kept</span>}</td>
                  <td>{models.active === v.version ? <b>live</b> : op && <button onClick={(e) => { e.stopPropagation(); activate(v.version); }}>Activate</button>}</td>
                </tr>
                {open === v.version && (
                  <tr><td colSpan={9}>
                    <div className="muted">{v.decision}</div>
                    <div className="filters">
                      {Object.entries(v.holdout?.per_class || {}).map(([l, f]) => <span key={l} className="chip">{l}: {pct(f)}</span>)}
                    </div>
                    {v.holdout?.confusions?.length > 0 && <div className="muted">Most confused: {v.holdout.confusions.map((c) => `${c.true}→${c.pred} (${c.n})`).join(", ")}</div>}
                    {v.candidates?.length > 1 && <div className="muted">Candidates: {v.candidates.map((c) => `${c.arch} ${pct(c.holdout.macro_f1)}`).join(" · ")}</div>}
                  </td></tr>
                )}
              </Fragment>
            ))}
          </tbody>
        </table>
        {models && models.history.length > 0 && (
          <details><summary className="muted">Activation history</summary>
            {models.history.map((h, i) => <div key={i} className="muted">{fmtTs(h.ts)}: v{h.from} → v{h.to} by {h.by || "auto"} ({h.reason})</div>)}
          </details>
        )}
      </div>
    </div>
  );
}

function Recorder({ task, labels, onDone }: { task: Task; labels: string[]; onDone: () => void }) {
  const { online, onFrame } = useLive();
  const [devices, setDevices] = useState<Device[]>([]);
  const [device, setDevice] = useState<number | null>(null);
  const [label, setLabel] = useState("");
  const [seconds, setSeconds] = useState(10);
  const [rec, setRec] = useState<LabelingStatus | null>(null);
  const [err, setErr] = useState("");

  useEffect(() => { api<Device[]>("/api/devices").then(setDevices); }, [online.size]);
  const live = devices.filter((d) => online.has(d.id));
  useEffect(() => { if (device == null && live.length) setDevice(live[0].id); }, [live.length]);
  useEffect(() => { setLabel(labels[0] || ""); }, [labels.join()]);
  useEffect(() => (device == null ? undefined : onFrame(device, (f) => {
    setRec((prev) => {
      if (prev?.state !== "done" && f.labeling?.state === "done") onDone();
      return f.labeling ?? null;
    });
  })), [device]);

  async function start() {
    setErr("");
    try {
      await api("/api/actions/record", { method: "POST", body: JSON.stringify({ device_id: device, task, label, seconds, delay: 3 }) });
    } catch (e) { setErr((e as Error).message); }
  }
  const busy = rec && rec.state !== "done";

  return (
    <div className="card recorder">
      <h3 style={{ marginTop: 0 }}>Record labelled clips</h3>
      <div className="muted">{task === "action"
        ? "One person performs the action in front of the phone; the largest person in view is recorded."
        : "Two people perform the interaction; the two largest people in view are recorded."} Record 3+ short sessions per label, from different angles and distances.</div>
      {live.length === 0 ? <div className="error">No phone is streaming. Start one from Devices.</div> : (
        <>
          <div className="filters">
            <select value={device ?? ""} onChange={(e) => setDevice(Number(e.target.value))}>
              {live.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
            </select>
            <select value={label} onChange={(e) => setLabel(e.target.value)}>
              {labels.map((l) => <option key={l}>{l}</option>)}
            </select>
            <select value={seconds} onChange={(e) => setSeconds(Number(e.target.value))}>
              {[5, 10, 20, 30].map((s) => <option key={s} value={s}>{s} s</option>)}
            </select>
            <button disabled={!!busy || !label} onClick={start}>Record</button>
          </div>
          {rec && (
            <div className={rec.state === "recording" ? "rec" : "muted"}>
              {rec.state === "countdown" && `Get ready: "${rec.label}" starts in ${Math.ceil(rec.remaining)} s`}
              {rec.state === "recording" && `● Recording "${rec.label}": ${Math.ceil(rec.remaining)} s left · ${rec.count} samples`}
              {rec.state === "done" && `Saved ${rec.count} "${rec.label}" samples.`}
            </div>
          )}
          {err && <div className="error">{err}</div>}
          {device != null && <VideoTile deviceId={device} name={live.find((d) => d.id === device)?.name || ""} />}
        </>
      )}
    </div>
  );
}
