// Per-user alert delivery outside the dashboard: e-mail, Telegram bot, webhook (backend: app/notify.py).
import { useEffect, useState } from "react";
import { BellRing, Mail, Send, Webhook } from "lucide-react";
import { toast } from "sonner";
import { api, ApiError, post, put } from "@/lib/api";
import { getPrefs } from "@/lib/prefs";
import { SEVERITIES, titleCase } from "@/lib/utils";
import { Badge, Button, Card, CardHeader, ErrorState, Field, Input, Select, Skeleton, Switch } from "./ui";

export interface NotifySettings {
  enabled: boolean; min_severity: string; categories: string[]; cooldown_s: number; email: string;
  telegram_bot_token: string; telegram_chat_id: string; webhook_url: string; include_snapshot: boolean;
  ui: Record<string, unknown>; smtp_configured?: boolean;
}
const CATS = ["person", "action", "anomaly", "interaction", "imu", "geofence", "gps", "fusion"];

export default function NotificationSettings() {
  const [n, setN] = useState<NotifySettings | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState<"" | "save" | "test">("");
  const load = () => api<NotifySettings>("/api/me/notifications").then((d) => { setN(d); setErr(null); })
    .catch((e) => setErr((e as ApiError).status === 404 ? "Notification settings need the updated server." : (e as Error).message));
  useEffect(() => { load(); }, []);
  if (err) return <ErrorState message={err} onRetry={load} />;
  if (!n) return <Skeleton className="h-64 rounded-xl" />;
  const set = (p: Partial<NotifySettings>) => setN({ ...n, ...p });

  async function save() {
    setBusy("save");
    try { const out = await put<NotifySettings>("/api/me/notifications", { ...n, ui: getPrefs() }); setN(out); toast.success("Notification settings saved"); }
    catch (e) { toast.error((e as Error).message); } finally { setBusy(""); }
  }
  async function test() {
    setBusy("test");
    try {
      await put("/api/me/notifications", { ...n, ui: getPrefs() });
      const res = await post<Record<string, string>>("/api/me/notifications/test");
      Object.entries(res).forEach(([ch, r]) => (r === "ok" ? toast.success(`${titleCase(ch)}: test sent`) : toast.error(`${titleCase(ch)} failed`, { description: r })));
    } catch (e) { toast.error((e as Error).message); } finally { setBusy(""); }
  }

  return (
    <Card className="xl:col-span-2">
      <CardHeader icon={<BellRing size={16} />} title="Alert notifications to my phone / inbox" subtitle="Get alerts even when nobody is watching the dashboard. These settings are yours; every user has their own."
        actions={<Switch checked={n.enabled} onChange={(v) => set({ enabled: v })} label={n.enabled ? "On" : "Off"} />} />
      <div className="grid gap-5 p-4 lg:grid-cols-3">
        <div className="space-y-3">
          <div className="flex items-center gap-2 text-sm font-medium text-slate-200"><Send size={15} className="text-sky-400" /> Telegram</div>
          <Field label="Bot token" hint="(from @BotFather)"><Input value={n.telegram_bot_token} onChange={(e) => set({ telegram_bot_token: e.target.value })} placeholder="123456:ABC-DEF…" autoComplete="off" /></Field>
          <Field label="Chat ID" hint="(your user or group id)"><Input value={n.telegram_chat_id} onChange={(e) => set({ telegram_chat_id: e.target.value })} placeholder="-1001234567890" /></Field>
        </div>
        <div className="space-y-3">
          <div className="flex items-center gap-2 text-sm font-medium text-slate-200"><Mail size={15} className="text-amber-400" /> E-mail {!n.smtp_configured && <Badge tone="amber">SMTP not set on server</Badge>}</div>
          <Field label="Send to"><Input type="email" value={n.email} onChange={(e) => set({ email: e.target.value })} placeholder="guard@example.com" /></Field>
          <div className="flex items-center gap-2 text-sm font-medium text-slate-200"><Webhook size={15} className="text-violet-400" /> Webhook</div>
          <Field label="URL" hint="(JSON POST, e.g. Slack/Discord/n8n)"><Input value={n.webhook_url} onChange={(e) => set({ webhook_url: e.target.value })} placeholder="https://…" /></Field>
        </div>
        <div className="space-y-3">
          <Field label="Notify from severity"><Select value={n.min_severity} onChange={(e) => set({ min_severity: e.target.value })}>{SEVERITIES.map((s) => <option key={s} value={s}>{titleCase(s)} and above</option>)}</Select></Field>
          <Field label="Quiet period per alert type"><Select value={n.cooldown_s} onChange={(e) => set({ cooldown_s: +e.target.value })}>{[0, 30, 60, 300, 900].map((c) => <option key={c} value={c}>{c ? `${c >= 60 ? c / 60 + " min" : c + " s"}` : "none"}</option>)}</Select></Field>
          <Switch checked={n.include_snapshot} onChange={(v) => set({ include_snapshot: v })} label="Attach camera snapshot" />
          <div>
            <div className="mb-1.5 text-xs font-medium text-slate-400">Categories <span className="font-normal text-slate-500">(none selected = all)</span></div>
            <div className="flex flex-wrap gap-1.5">
              {CATS.map((c) => {
                const on = n.categories.includes(c);
                return <button key={c} type="button" aria-pressed={on} onClick={() => set({ categories: on ? n.categories.filter((x) => x !== c) : [...n.categories, c] })}
                  className={`rounded-md px-2 py-1 text-xs ring-1 ring-inset transition ${on ? "bg-brand/15 text-brand ring-brand/40" : "text-slate-400 ring-line hover:text-slate-200"}`}>{titleCase(c)}</button>;
              })}
            </div>
          </div>
        </div>
      </div>
      <div className="flex justify-end gap-2 border-t border-line px-4 py-3">
        <Button variant="outline" onClick={test} loading={busy === "test"}>Send test</Button>
        <Button variant="primary" onClick={save} loading={busy === "save"}>Save</Button>
      </div>
    </Card>
  );
}
