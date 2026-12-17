import { Activity, BarChart3, Bell, FingerprintPattern, HeartPulse, Rocket, ScrollText, BrainCircuit, Cctv, Film, LayoutDashboard, Map, Settings, ShieldCheck, Smartphone, UserSquare2, Users } from "lucide-react";
import type { Role } from "@/lib/api";

export interface NavItem { to: string; label: string; icon: typeof Activity; minRole?: Role; keywords?: string }
export const ALL_NAV: { section: string; items: NavItem[] }[] = [
  { section: "Monitor", items: [
    { to: "/", label: "Overview", icon: LayoutDashboard, keywords: "home kpi summary" },
    { to: "/live", label: "Live Wall", icon: Cctv, keywords: "cameras video grid" },
    { to: "/map", label: "Live Map", icon: Map, keywords: "gps trails geofence" },
    { to: "/sensors", label: "Wearables", icon: Activity, keywords: "imu gyro accelerometer telemetry" },
    { to: "/health", label: "System Health", icon: HeartPulse, keywords: "latency fps stream status cameras uptime" },
  ] },
  { section: "Investigate", items: [
    { to: "/alerts", label: "Alerts & Events", icon: Bell, keywords: "incidents timeline acknowledge" },
    { to: "/recordings", label: "Recordings", icon: Film, keywords: "footage clips playback" },
    { to: "/identities", label: "Identities", icon: FingerprintPattern, keywords: "person id re-identification duplicates merge split journey who" },
    { to: "/reports", label: "Reports", icon: BarChart3, keywords: "analytics heatmap statistics pdf export" },
  ] },
  { section: "Configure", items: [
    { to: "/people", label: "People", icon: UserSquare2, keywords: "faces enrol watchlist" },
    { to: "/rules", label: "Rules & Zones", icon: ShieldCheck, keywords: "alert rules geofences" },
    { to: "/devices", label: "Devices", icon: Smartphone, keywords: "phones cameras pair qr" },
    { to: "/training", label: "AI Models", icon: BrainCircuit, keywords: "training retrain labels dataset" },
  ] },
  { section: "Administration", items: [
    { to: "/users", label: "Users & Roles", icon: Users, minRole: "admin", keywords: "accounts operators" },
    { to: "/audit", label: "Audit Log", icon: ScrollText, minRole: "admin", keywords: "history who changed security log" },
    { to: "/settings", label: "Settings", icon: Settings, keywords: "preferences sound notifications telegram email webhook" },
    { to: "/setup", label: "Setup Guide", icon: Rocket, minRole: "admin", keywords: "onboarding first run wizard getting started" },
  ] },
];
/** Pages switched off for now to keep the portal simple (2026-12-17 review). They still open by URL; delete a
 *  path from this list to bring its menu entry back. */
export const HIDDEN = new Set(["/users", "/audit", "/setup", "/health", "/reports"]);
export const NAV = ALL_NAV.map((g) => ({ ...g, items: g.items.filter((i) => !HIDDEN.has(i.to)) })).filter((g) => g.items.length > 0);
const LEVEL: Record<Role, number> = { viewer: 0, operator: 1, admin: 2 };
export const allowed = (item: NavItem, role?: Role) => !item.minRole || (role ? LEVEL[role] >= LEVEL[item.minRole] : false);
