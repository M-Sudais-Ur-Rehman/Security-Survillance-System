// "Was this right?" for an event that carries a keypoint window. Confirm or pick the correct label;
// the window becomes a training sample and drives automatic retraining (backend app/api/actions.py).
import { useEffect, useState } from "react";
import { api, EventRow, Feedback } from "../lib/api";
import { canOperate, useAuth } from "../lib/auth";

let labelCache: Promise<Record<string, string[]>> | null = null;
const getLabels = () => (labelCache ??= api<Record<string, string[]>>("/api/actions/labels"));

export default function FeedbackBox({ event, onSaved }: { event: EventRow; onSaved: (e: EventRow) => void }) {
  const { user } = useAuth();
  const task = event.data.task as string | undefined;
  const fb = event.data.feedback as Feedback | undefined;
  const [labels, setLabels] = useState<string[]>([]);
  const [choice, setChoice] = useState("");
  const [err, setErr] = useState("");
  useEffect(() => { if (task) getLabels().then((l) => setLabels(l[task] || [])); }, [task]);
  useEffect(() => { setChoice(""); setErr(""); }, [event.id]);
  if (!task || !event.data.window_file) return null;

  const isLabel = labels.includes(event.type);
  async function send(correct: boolean, label?: string) {
    setErr("");
    try {
      onSaved(await api<EventRow>(`/api/events/${event.id}/feedback`, { method: "POST", body: JSON.stringify({ correct, label }) }));
    } catch (e) { setErr((e as Error).message); }
  }

  return (
    <div className="feedback">
      <b>{task === "action" ? "What was the person doing?" : "What were the people doing?"}</b>
      {fb && <div className="muted">Reviewed by {fb.by}: <b>{fb.label}</b> {fb.correct ? "(confirmed)" : "(corrected)"} · used for training</div>}
      {canOperate(user) && (
        <div className="filters">
          {isLabel && <button onClick={() => send(true)}>✓ Correct: {event.type}</button>}
          <select value={choice} onChange={(e) => setChoice(e.target.value)}>
            <option value="">{isLabel ? "Wrong, it was…" : "Pick the label…"}</option>
            {labels.filter((l) => l !== event.type || !isLabel).map((l) => <option key={l} value={l}>{l}</option>)}
          </select>
          <button disabled={!choice} onClick={() => send(choice === event.type, choice)}>Save</button>
        </div>
      )}
      {err && <div className="error">{err}</div>}
    </div>
  );
}
