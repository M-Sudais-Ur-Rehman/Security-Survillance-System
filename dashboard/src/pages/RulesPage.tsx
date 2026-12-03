// Alert rules decide which detections become alerts (specific person, specific action, anomaly, interaction, zone).
import { FormEvent, useState } from "react";
import { Link } from "react-router-dom";
import { Footprints, MapPin, Plus, ScanFace, ShieldCheck, Trash2, TriangleAlert, Users, Activity, Navigation } from "lucide-react";
import { toast } from "sonner";
import { del, Geofence, LabelSet, patch, Person, post, Rule } from "@/lib/api";
import { canOperate, useAuth } from "@/lib/auth";
import { useApi } from "@/lib/hooks";
import { useLive } from "@/lib/live";
import { DEFAULT_LABELS, titleCase } from "@/lib/utils";
import { Badge, Button, Card, CardHeader, EmptyState, Field, Input, Modal, PageHeader, Select, SeverityBadge, Switch, Table } from "@/components/ui";

const KINDS = [
  { value: "person", label: "Specific person", icon: ScanFace, help: "Alert when an enrolled face is recognised." },
  { value: "action", label: "Action", icon: Footprints, help: "Alert on a recognised action (fall, running, punching…)." },
  { value: "anomaly", label: "Anomaly", icon: TriangleAlert, help: "Loitering, crowding, unusual motion." },
  { value: "interaction", label: "Interaction", icon: Users, help: "Two-person interactions such as fights or approaches." },
  { value: "imu", label: "Wearable", icon: Activity, help: "Wearable events: fall, SOS, no-recovery." },
  { value: "geofence", label: "Geofence", icon: MapPin, help: "Zone enter / exit / breach." },
  { value: "gps", label: "GPS", icon: Navigation, help: "Speeding, route deviation, GPS lost." },
];
const TARGETS: Record<string, string[]> = {
  anomaly: ["*", "fall", "loitering", "running", "crowd"],
  interaction: ["*", "interaction", "approach", "fight"],
  imu: ["*", "fall", "fall_no_recovery", "sos", "camera_moved"],
  geofence: ["*", "breach", "enter", "exit", "dwell"],
  gps: ["*", "loitering", "route_deviation", "speeding", "gps_lost"],
};

export default function RulesPage() {
  const { user } = useAuth();
  const devices = useLive((s) => s.devices);
  const { data: rules = [], setData: setRules, reload } = useApi<Rule[]>("/api/rules");
  const { data: persons = [] } = useApi<Person[]>("/api/persons");
  const { data: fences = [] } = useApi<Geofence[]>("/api/geofences");
  const { data: labels } = useApi<LabelSet>("/api/actions/labels");
  const [open, setOpen] = useState(false);
  const [form, setForm] = useState({ name: "", kind: "action", target: "*", device_id: "", severity: "high", record_clip: true });
  const can = canOperate(user);

  const actionTargets = ["*", ...((labels ?? DEFAULT_LABELS).action)];
  const targets: [string, string][] = form.kind === "person"
    ? [["*", "Any enrolled person"], ...persons.map((p) => [String(p.id), `${p.name} (${p.category})`] as [string, string])]
    : (form.kind === "action" ? actionTargets : TARGETS[form.kind] || ["*"]).map((t) => [t, t === "*" ? "Any" : titleCase(t)]);
  const targetName = (r: Rule) => r.target === "*" ? "Any" : r.kind === "person" ? persons.find((p) => String(p.id) === r.target)?.name ?? `#${r.target}` : titleCase(r.target);

  async function add(e: FormEvent) {
    e.preventDefault();
    try {
      await post("/api/rules", { ...form, device_id: form.device_id ? Number(form.device_id) : null });
      toast.success("Rule created"); setOpen(false); setForm({ ...form, name: "" }); reload();
    } catch (err) { toast.error((err as Error).message); }
  }
  async function toggle(r: Rule) {
    setRules(rules.map((x) => (x.id === r.id ? { ...x, enabled: !x.enabled } : x)));
    try { await patch(`/api/rules/${r.id}`, { enabled: !r.enabled }); }
    catch (e) { toast.error((e as Error).message); reload(); }
  }
  async function remove(r: Rule) { await del(`/api/rules/${r.id}`); toast("Rule deleted"); reload(); }
  const Kind = KINDS.find((k) => k.value === form.kind)!;

  return (
    <div className="p-4 lg:p-6">
      <PageHeader title="Rules & Zones" subtitle="Decide which detections raise alerts, how severe they are and whether to record" icon={<ShieldCheck size={20} />}
        actions={can && <Button variant="primary" onClick={() => setOpen(true)}><Plus size={15} /> New rule</Button>} />
      <div className="grid gap-5 xl:grid-cols-[1fr_340px]">
        <div>
          {rules.length === 0 ? (
            <EmptyState icon={<ShieldCheck size={22} />} title="No custom rules" action={can && <Button variant="primary" onClick={() => setOpen(true)}>Create a rule</Button>}>
              Built-in alerts still fire for falls (camera or wearable), fights, watchlist face matches and geofence breaches.
            </EmptyState>
          ) : (
            <Table>
              <thead><tr><th>Rule</th><th>Trigger</th><th>Scope</th><th>Severity</th><th>Clip</th><th>Enabled</th><th /></tr></thead>
              <tbody>
                {rules.map((r) => {
                  const K = KINDS.find((k) => k.value === r.kind);
                  return (
                    <tr key={r.id} className={r.enabled ? "" : "opacity-50"}>
                      <td className="font-medium text-slate-100">{r.name}</td>
                      <td><div className="flex items-center gap-2 text-slate-300">{K && <K.icon size={14} className="text-brand" />}{titleCase(r.kind)} · {targetName(r)}</div></td>
                      <td className="text-slate-400">{r.device_id ? devices.find((d) => d.id === r.device_id)?.name ?? `#${r.device_id}` : "All devices"}</td>
                      <td><SeverityBadge severity={r.severity} /></td>
                      <td>{r.record_clip ? <Badge tone="brand">record</Badge> : <span className="text-slate-600">—</span>}</td>
                      <td><Switch checked={r.enabled} onChange={() => toggle(r)} disabled={!can} /></td>
                      <td className="text-right">{can && <button aria-label={`Delete rule ${r.name}`} onClick={() => remove(r)} className="rounded p-1.5 text-slate-500 hover:bg-red-500/10 hover:text-red-300"><Trash2 size={14} /></button>}</td>
                    </tr>
                  );
                })}
              </tbody>
            </Table>
          )}
        </div>
        <div className="space-y-5">
          <Card>
            <CardHeader icon={<MapPin size={16} />} title="Geofences" subtitle={`${fences.length} zone(s)`} actions={<Link to="/map" className="text-xs text-brand hover:underline">Edit on map →</Link>} />
            <div className="divide-y divide-line/60">
              {fences.length === 0 && <div className="p-4 text-sm text-slate-500">Draw zones on the Live Map.</div>}
              {fences.map((f) => (
                <div key={f.id} className="flex items-center gap-2 px-4 py-2.5 text-sm">
                  <MapPin size={14} className={f.mode === "inside" ? "text-red-400" : "text-amber-400"} />
                  <span className="flex-1 text-slate-200">{f.name}</span><Badge tone={f.mode === "inside" ? "red" : "amber"}>alert {f.mode}</Badge>
                </div>
              ))}
            </div>
          </Card>
          <Card className="p-4 text-sm text-slate-400">
            <div className="mb-2 font-semibold text-slate-200">Built-in protections</div>
            <ul className="list-disc space-y-1 pl-5">
              <li>Fall detected by camera pose or wearable IMU</li><li>Fight / violent interaction</li><li>Watchlist face match</li><li>Geofence breach</li>
            </ul>
          </Card>
        </div>
      </div>

      <Modal open={open} onClose={() => setOpen(false)} title="New alert rule" footer={<><Button variant="ghost" onClick={() => setOpen(false)}>Cancel</Button><Button variant="primary" type="submit" form="rule">Create rule</Button></>}>
        <form id="rule" onSubmit={add} className="space-y-4">
          <Field label="Rule name"><Input required value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} placeholder="e.g. Fall in warehouse" /></Field>
          <div>
            <div className="mb-1.5 text-xs font-medium text-slate-400">Trigger type</div>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              {KINDS.map((k) => (
                <button type="button" key={k.value} onClick={() => setForm({ ...form, kind: k.value, target: "*" })}
                  className={`flex flex-col items-center gap-1 rounded-lg border p-2.5 text-xs transition ${form.kind === k.value ? "border-brand/60 bg-brand/10 text-white" : "border-line text-slate-400 hover:border-line-strong"}`}>
                  <k.icon size={17} />{k.label}
                </button>
              ))}
            </div>
            <p className="mt-1.5 text-xs text-slate-500">{Kind.help}</p>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Target"><Select value={form.target} onChange={(e) => setForm({ ...form, target: e.target.value })}>{targets.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</Select></Field>
            <Field label="Devices"><Select value={form.device_id} onChange={(e) => setForm({ ...form, device_id: e.target.value })}><option value="">All devices</option>{devices.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</Select></Field>
            <Field label="Severity"><Select value={form.severity} onChange={(e) => setForm({ ...form, severity: e.target.value })}>{["low", "medium", "high", "critical"].map((s) => <option key={s} value={s}>{titleCase(s)}</option>)}</Select></Field>
            <div className="flex items-end pb-2"><Switch checked={form.record_clip} onChange={(v) => setForm({ ...form, record_clip: v })} label="Record video clip" /></div>
          </div>
        </form>
      </Modal>
    </div>
  );
}
