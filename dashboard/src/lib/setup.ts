// First-run setup checklist, computed from live server state (no extra backend needed).
import { useMemo } from "react";
import { AuditRow, Geofence, Health, Person, Rule, User } from "./api";
import { useApi } from "./hooks";
import { useLive } from "./live";

export interface SetupStep { id: string; title: string; text: string; done: boolean; to: string; cta: string; optional?: boolean }

export function useSetupSteps(enabled = true) {
  const devices = useLive((s) => s.devices);
  const online = useLive((s) => s.online);
  const devicesLoaded = useLive((s) => s.devicesLoaded);
  const q = (p: string) => (enabled ? p : null);
  const { data: health } = useApi<Health>(q("/api/health"));
  const { data: persons } = useApi<Person[]>(q("/api/persons"));
  const { data: rules } = useApi<Rule[]>(q("/api/rules"));
  const { data: fences } = useApi<Geofence[]>(q("/api/geofences"));
  const { data: users } = useApi<User[]>(q("/api/auth/users"));
  const { data: pw } = useApi<AuditRow[]>(q("/api/audit?action=user.password&limit=5"));
  const { data: notif } = useApi<{ enabled: boolean }>(q("/api/me/notifications"));
  const loaded = devicesLoaded && health !== undefined && persons !== undefined;

  const steps: SetupStep[] = useMemo(() => [
    { id: "password", title: "Secure the admin account", text: "Replace the default admin password from backend/.env with a strong one.", done: !!pw?.length || localStorage.getItem("cc.pwChanged") === "1", to: "/settings", cta: "Change password" },
    { id: "ai", title: "Install the AI models", text: "YOLO pose and face-recognition models enable person, action and identity detection.", done: !!(health?.yolo_installed && health?.face_models && health?.ml_enabled), to: "/health", cta: "Check status" },
    { id: "device", title: "Add your first camera or phone", text: "Register a phone (camera + GPS + motion) or an IP/USB camera.", done: devices.length > 0, to: "/devices", cta: "Add device" },
    { id: "connect", title: "Connect a device", text: "Scan the QR code on a phone on the same Wi-Fi, or start an IP camera stream.", done: online.size > 0 || devices.some((d) => d.last_seen), to: "/devices", cta: "Pair a phone" },
    { id: "people", title: "Enrol people to recognise", text: "Add watchlist, staff or VIP faces for identity alerts.", done: (persons?.length ?? 0) > 0, to: "/people", cta: "Enrol a person", optional: true },
    { id: "rules", title: "Define rules and zones", text: "Choose which detections alert, and draw restricted areas or patrol routes.", done: (rules?.length ?? 0) + (fences?.length ?? 0) > 0, to: "/rules", cta: "Create a rule" },
    { id: "notify", title: "Get alerts on your phone", text: "Send alerts to Telegram, e-mail or a webhook when nobody is at the console.", done: !!notif?.enabled, to: "/settings", cta: "Set up notifications", optional: true },
    { id: "team", title: "Invite your team", text: "Create operator and viewer accounts so every action is attributable.", done: (users?.length ?? 0) > 1, to: "/users", cta: "Add users", optional: true },
  ], [pw, health, devices, online, persons, rules, fences, notif, users]);
  const done = steps.filter((s) => s.done).length;
  return { steps, done, total: steps.length, loaded, complete: steps.filter((s) => !s.optional).every((s) => s.done) };
}
