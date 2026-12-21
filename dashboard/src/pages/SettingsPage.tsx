import { FormEvent, useState } from "react";
import { Bell, Cpu, KeyRound, Monitor, Server, Settings, Volume2 } from "lucide-react";
import { toast } from "sonner";
import { ApiError, Health, post } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { useApi, useServerInfo } from "@/lib/hooks";
import { useLive } from "@/lib/live";
import { usePrefs } from "@/lib/prefs";
import { playAlert, unlockAudio } from "@/lib/sound";
import { SEVERITIES, titleCase } from "@/lib/utils";
import { Badge, Button, Card, CardHeader, Field, Input, PageHeader, Select, Switch } from "@/components/ui";
import NotificationSettings from "@/components/NotificationSettings";

export default function SettingsPage() {
  const { user } = useAuth();
  const [prefs, setPrefs] = usePrefs();
  const connected = useLive((s) => s.connected);
  const { data: health } = useApi<Health>("/api/health");
  const { info, host } = useServerInfo();
  const [pw, setPw] = useState({ current: "", next: "" });
  const notifPerm = "Notification" in window ? Notification.permission : "unsupported";

  async function changePw(e: FormEvent) {
    e.preventDefault();
    try { await post("/api/auth/me/password", { current_password: pw.current, new_password: pw.next }); toast.success("Password changed"); localStorage.setItem("cc.pwChanged", "1"); setPw({ current: "", next: "" }); }
    catch (err) { toast.error((err as ApiError).status === 404 ? "Password change needs the updated server" : (err as Error).message); }
  }

  return (
    <div className="p-4 lg:p-6">
      <PageHeader title="Settings" subtitle="Preferences for this browser, your account and server status" icon={<Settings size={20} />} />
      <div className="grid gap-5 xl:grid-cols-2">
        <NotificationSettings />
        <Card>
          <CardHeader icon={<Bell size={16} />} title="In-dashboard alerts" subtitle="Saved to your account, so they follow you to any browser" />
          <div className="space-y-4 p-4">
            <div className="flex flex-wrap items-center gap-4">
              <Switch checked={prefs.sound} onChange={(v) => setPrefs({ sound: v })} label="Alarm sound" />
              <Field label="Sound from severity" className="w-40"><Select value={prefs.soundMinSeverity} onChange={(e) => setPrefs({ soundMinSeverity: e.target.value })}>{SEVERITIES.map((s) => <option key={s} value={s}>{titleCase(s)}+</option>)}</Select></Field>
              <Button size="sm" variant="outline" onClick={() => { unlockAudio(); playAlert(prefs.soundMinSeverity); }}><Volume2 size={14} /> Test</Button>
            </div>
            <Field label="Pop-up toasts from severity" className="w-56"><Select value={prefs.toastMinSeverity} onChange={(e) => setPrefs({ toastMinSeverity: e.target.value })}>{SEVERITIES.map((s) => <option key={s} value={s}>{titleCase(s)}+</option>)}</Select></Field>
            <div className="flex flex-wrap items-center gap-3">
              <Switch checked={prefs.desktopNotifications} onChange={(v) => setPrefs({ desktopNotifications: v })} label="Desktop notifications when the tab is hidden" />
              <Badge tone={notifPerm === "granted" ? "green" : "amber"}>{notifPerm}</Badge>
              {notifPerm === "default" && <Button size="sm" variant="outline" onClick={() => Notification.requestPermission().then(() => location.reload())}>Allow</Button>}
            </div>
          </div>
        </Card>
        <Card>
          <CardHeader icon={<Monitor size={16} />} title="Display" />
          <div className="space-y-4 p-4">
            <div className="flex flex-wrap gap-5">
              <Switch checked={prefs.showBoxes} onChange={(v) => setPrefs({ showBoxes: v })} label="Detection boxes" />
              <Switch checked={prefs.showSkeleton} onChange={(v) => setPrefs({ showSkeleton: v })} label="Pose skeletons" />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <Field label="Live wall layout"><Select value={prefs.gridColumns} onChange={(e) => setPrefs({ gridColumns: +e.target.value as 0 })}><option value={0}>Auto</option><option value={1}>1 × 1</option><option value={2}>2 × 2</option><option value={3}>3 × 3</option><option value={4}>4 × 4</option></Select></Field>
              <Field label="Map style"><Select value={prefs.mapTiles === "dark" ? "light" : prefs.mapTiles} onChange={(e) => setPrefs({ mapTiles: e.target.value as "light" })}><option value="light">Plain (follows theme)</option><option value="streets">Streets</option><option value="satellite">Satellite</option></Select></Field>
            </div>
          </div>
        </Card>
        <Card>
          <CardHeader icon={<Server size={16} />} title="Server & network" />
          <div className="space-y-3 p-4 text-sm">
            <div className="flex justify-between"><span className="text-slate-400">Live connection</span><Badge tone={connected ? "green" : "red"}>{connected ? "connected" : "disconnected"}</Badge></div>
            <div className="flex justify-between"><span className="text-slate-400">LAN addresses</span><span className="font-mono text-slate-200">{info?.lan_ips?.join(", ") ?? "unknown"}</span></div>
            <Field label="Address used in phone links (overrides auto-detect)">
              <Input defaultValue={prefs.sensorHost} placeholder={host ?? "192.168.1.20:8000"} onBlur={(e) => { setPrefs({ sensorHost: e.target.value.trim() }); toast.success("Saved"); }} />
            </Field>
          </div>
        </Card>
        <Card>
          <CardHeader icon={<Cpu size={16} />} title="AI engine" />
          <div className="space-y-2 p-4 text-sm">
            {[["ML pipeline", health?.ml_enabled], ["YOLO pose model", health?.yolo_installed], ["Face recognition models", health?.face_models]].map(([k, v]) => (
              <div key={k as string} className="flex justify-between"><span className="text-slate-400">{k}</span><Badge tone={v ? "green" : "amber"}>{v ? "ready" : "not installed"}</Badge></div>
            ))}
            <p className="pt-2 text-xs text-slate-500">Run <code>python scripts/download_models.py</code> in backend/ to install missing models.</p>
          </div>
        </Card>
        <Card>
          <CardHeader icon={<KeyRound size={16} />} title="Your account" subtitle={`${user?.username} · ${user?.role}`} />
          <form onSubmit={changePw} className="grid gap-3 p-4 sm:grid-cols-[1fr_1fr_auto] sm:items-end">
            <Field label="Current password"><Input type="password" required value={pw.current} onChange={(e) => setPw({ ...pw, current: e.target.value })} /></Field>
            <Field label="New password"><Input type="password" required minLength={8} value={pw.next} onChange={(e) => setPw({ ...pw, next: e.target.value })} /></Field>
            <Button variant="primary" type="submit">Change</Button>
          </form>
        </Card>
      </div>
    </div>
  );
}
