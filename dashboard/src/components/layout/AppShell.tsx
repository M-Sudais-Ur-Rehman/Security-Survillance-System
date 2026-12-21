import { ReactNode, useEffect, useMemo, useState } from "react";
import { Link, NavLink, useLocation, useNavigate } from "react-router-dom";
import { Bell, ChevronsLeft, ChevronsRight, LogOut, Menu, Moon, Search, ShieldHalf, Sun, Volume2, VolumeX, Wifi, WifiOff, X } from "lucide-react";
import { useAuth } from "@/lib/auth";
import { useLive, useLiveStore } from "@/lib/live";
import { loadPrefsFromServer, Prefs, startPrefsSync, usePrefs } from "@/lib/prefs";
import { api, put } from "@/lib/api";
import { unlockAudio } from "@/lib/sound";
import { cn, sevStyle, titleCase } from "@/lib/utils";
import { timeAgo } from "@/lib/api";
import { Kbd, SeverityBadge } from "@/components/ui";
import { ALL_NAV, allowed, NAV } from "./nav";
import CommandPalette from "./CommandPalette";

function Clock() {
  const [now, setNow] = useState(new Date());
  useEffect(() => { const t = setInterval(() => setNow(new Date()), 1000); return () => clearInterval(t); }, []);
  return (
    <div className="hidden text-right leading-tight md:block">
      <div className="font-mono text-sm text-slate-100">{now.toLocaleTimeString([], { hour12: false })}</div>
      <div className="text-[10px] uppercase tracking-wider text-slate-500">{now.toLocaleDateString([], { weekday: "short", day: "2-digit", month: "short", year: "numeric" })}</div>
    </div>
  );
}

function AlertBell() {
  const events = useLive((s) => s.events);
  const unseen = useLive((s) => s.unseenAlerts);
  const devices = useLive((s) => s.devices);
  const store = useLiveStore();
  const [open, setOpen] = useState(false);
  const alerts = useMemo(() => events.filter((e) => e.alert).slice(0, 8), [events]);
  const nav = useNavigate();
  return (
    <div className="relative">
      <button aria-label={`Alerts${unseen ? `, ${unseen} new` : ""}`} aria-expanded={open} onClick={() => { setOpen(!open); store.markAlertsSeen(); }}
        className={cn("relative grid h-9 w-9 place-items-center rounded-lg border border-line text-slate-300 hover:bg-white/5", unseen > 0 && "text-slate-100")}>
        <Bell size={17} />
        {unseen > 0 && <span className="absolute -right-1 -top-1 min-w-[18px] rounded-full bg-brand-600 px-1 text-center text-[10px] font-bold leading-[18px] text-white">{unseen > 99 ? "99+" : unseen}</span>}
      </button>
      {open && (
        <>
          <div className="fixed inset-0 z-40" onClick={() => setOpen(false)} />
          <div className="absolute right-0 z-50 mt-2 w-96 overflow-hidden rounded-xl border border-line bg-bg-panel shadow-2xl animate-fade-in">
            <div className="flex items-center justify-between border-b border-line px-4 py-2.5">
              <span className="text-sm font-semibold text-white">Recent alerts</span>
              <Link to="/alerts" onClick={() => setOpen(false)} className="text-xs text-brand hover:underline">Open alerts center</Link>
            </div>
            <div className="max-h-96 overflow-y-auto">
              {alerts.length === 0 && <div className="px-4 py-8 text-center text-sm text-slate-500">No alerts this session.</div>}
              {alerts.map((e) => (
                <button key={e.id} onClick={() => { setOpen(false); nav(`/alerts?event=${e.id}`); }}
                  className="flex w-full items-start gap-3 border-b border-line/60 px-4 py-2.5 text-left hover:bg-white/[.03]">
                  <span className={cn("mt-1.5 h-2 w-2 shrink-0 rounded-full", sevStyle(e.severity).dot)} />
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-sm text-slate-100">{titleCase(e.type)}{e.data?.name ? ` · ${e.data.name}` : ""}</div>
                    <div className="truncate text-xs text-slate-500">{devices.find((d) => d.id === e.device_id)?.name ?? `Device ${e.device_id}`} · {timeAgo(e.ts)}</div>
                  </div>
                  <SeverityBadge severity={e.severity} />
                </button>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function Sidebar({ collapsed, setCollapsed, mobileOpen, closeMobile }: { collapsed: boolean; setCollapsed: (v: boolean) => void; mobileOpen: boolean; closeMobile: () => void }) {
  const { user, logout } = useAuth();
  const events = useLive((s) => s.events);
  const online = useLive((s) => s.online);
  const devices = useLive((s) => s.devices);
  const counts = useLive((s) => s.counts);
  const localOpen = useMemo(() => events.filter((e) => e.alert && !e.acknowledged_at).length, [events]);
  const openAlerts = counts?.unacknowledged ?? localOpen; // server truth; local count until it loads
  return (
    <>
      {mobileOpen && <div className="fixed inset-0 z-40 bg-black/60 lg:hidden" onClick={closeMobile} />}
      <aside className={cn(
        "fixed inset-y-0 left-0 z-50 flex flex-col print:hidden border-r border-line bg-bg-soft/95 backdrop-blur transition-all duration-200 lg:static lg:translate-x-0",
        collapsed ? "w-[68px]" : "w-64", mobileOpen ? "translate-x-0" : "-translate-x-full",
      )}>
        <div className="flex h-16 items-center gap-3 border-b border-line px-4">
          <div className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-gradient-to-br from-brand-400 to-blue-600 text-slate-950 shadow-glow">
            <ShieldHalf size={20} strokeWidth={2.4} />
          </div>
          {!collapsed && (
            <div className="min-w-0">
              <div className="text-sm font-bold tracking-wide text-white">SENTINEL</div>
              <div className="text-[10px] uppercase tracking-[.2em] text-slate-500">Command Center</div>
            </div>
          )}
          <button aria-label="Close navigation" onClick={closeMobile} className="ml-auto text-slate-400 lg:hidden"><X size={18} /></button>
        </div>
        <nav aria-label="Main" className="flex-1 overflow-y-auto px-3 py-4">
          {NAV.map((g) => {
            const items = g.items.filter((i) => allowed(i, user?.role));
            if (!items.length) return null;
            return (
              <div key={g.section} className="mb-5">
                {!collapsed && <div className="mb-1.5 px-2 text-[10px] font-semibold uppercase tracking-[.18em] text-slate-500">{g.section}</div>}
                {items.map((i) => (
                  <NavLink key={i.to} to={i.to} end={i.to === "/"} onClick={closeMobile} title={collapsed ? i.label : undefined}
                    className={({ isActive }) => cn(
                      "group relative mb-0.5 flex items-center gap-3 rounded-lg px-2.5 py-2 text-sm transition",
                      isActive ? "bg-brand/10 text-white" : "text-slate-400 hover:bg-white/[.04] hover:text-slate-100",
                      collapsed && "justify-center px-0",
                    )}>
                    {({ isActive }) => (
                      <>
                        {isActive && <span className="absolute left-0 top-1/2 h-5 w-[3px] -translate-y-1/2 rounded-r bg-brand" />}
                        <i.icon size={18} className={isActive ? "text-brand" : ""} />
                        {!collapsed && <span className="flex-1">{i.label}</span>}
                        {i.to === "/alerts" && openAlerts > 0 && (
                          <span key={openAlerts} className={cn("rounded-full bg-slate-500/15 px-1.5 text-[10px] font-semibold leading-[18px] text-slate-300", collapsed && "absolute right-1 top-0.5")}>{openAlerts > 999 ? "999+" : openAlerts}</span>
                        )}
                        {i.to === "/devices" && !collapsed && <span className="text-[11px] text-slate-500">{online.size}/{devices.length}</span>}
                      </>
                    )}
                  </NavLink>
                ))}
              </div>
            );
          })}
        </nav>
        <div className="border-t border-line p-3">
          <div className={cn("flex items-center gap-3 rounded-lg p-2", collapsed && "justify-center")}>
            <div className="grid h-8 w-8 shrink-0 place-items-center rounded-full bg-gradient-to-br from-violet-500 to-brand-600 text-xs font-bold uppercase text-white">
              {user?.username.slice(0, 2)}
            </div>
            {!collapsed && (
              <div className="min-w-0 flex-1">
                <div className="truncate text-sm font-medium text-slate-100">{user?.username}</div>
                <div className="text-[11px] capitalize text-slate-500">{user?.role}</div>
              </div>
            )}
            {!collapsed && <button onClick={logout} title="Sign out" aria-label="Sign out" className="rounded-md p-1.5 text-slate-400 hover:bg-white/5 hover:text-red-300"><LogOut size={16} /></button>}
          </div>
          <button aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"} onClick={() => setCollapsed(!collapsed)} className="mt-1 hidden w-full items-center justify-center gap-2 rounded-lg py-1.5 text-xs text-slate-500 hover:bg-white/5 hover:text-slate-300 lg:flex">
            {collapsed ? <ChevronsRight size={15} /> : <><ChevronsLeft size={15} /> Collapse</>}
          </button>
        </div>
      </aside>
    </>
  );
}

export default function AppShell({ children }: { children: ReactNode }) {
  const [collapsed, setCollapsed] = useState(localStorage.getItem("cc.sidebar") === "1");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const connected = useLive((s) => s.connected);
  const online = useLive((s) => s.online);
  const [prefs, setPrefs] = usePrefs();
  const loc = useLocation();
  const current = ALL_NAV.flatMap((g) => g.items).find((i) => (i.to === "/" ? loc.pathname === "/" : loc.pathname.startsWith(i.to)));

  useEffect(() => { localStorage.setItem("cc.sidebar", collapsed ? "1" : "0"); }, [collapsed]);
  useEffect(() => {
    // Per-user preferences follow the operator across browsers.
    let stop = () => {};
    api<{ ui?: Partial<Prefs> } & Record<string, unknown>>("/api/me/notifications").then((n) => {
      loadPrefsFromServer(n.ui);
      stop = startPrefsSync(async (p) => {
        const cur = await api<Record<string, unknown>>("/api/me/notifications");
        await put("/api/me/notifications", { ...cur, ui: p });
      });
    }).catch(() => undefined);
    return () => stop();
  }, []);
  useEffect(() => {
    const h = (e: KeyboardEvent) => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); setPaletteOpen((v) => !v); } };
    window.addEventListener("keydown", h);
    // Browsers only allow audio after a user gesture; unlock on first click.
    window.addEventListener("pointerdown", unlockAudio, { once: true });
    return () => window.removeEventListener("keydown", h);
  }, []);

  return (
    <div className="flex h-screen overflow-hidden bg-bg bg-grid print:h-auto print:overflow-visible">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-[2000] focus:rounded-lg focus:bg-brand focus:px-3 focus:py-2 focus:text-slate-950">Skip to content</a>
      <Sidebar collapsed={collapsed} setCollapsed={setCollapsed} mobileOpen={mobileOpen} closeMobile={() => setMobileOpen(false)} />
      <div className="flex min-w-0 flex-1 flex-col print:block">
        <header className="print:hidden flex h-16 shrink-0 items-center gap-3 border-b border-line bg-bg-soft/70 px-4 backdrop-blur lg:px-6">
          <button aria-label="Open navigation" className="rounded-md p-1.5 text-slate-400 hover:bg-white/5 lg:hidden" onClick={() => setMobileOpen(true)}><Menu size={20} /></button>
          <div className="hidden min-w-0 sm:block">
            <div className="text-[10px] uppercase tracking-[.18em] text-slate-500">{ALL_NAV.find((g) => g.items.includes(current!))?.section ?? "Command"}</div>
            <div className="truncate text-sm font-semibold text-white">{current?.label ?? "Command Center"}</div>
          </div>
          <button onClick={() => setPaletteOpen(true)}
            className="ml-auto flex h-9 w-full max-w-xs items-center gap-2 rounded-lg border border-line bg-bg-panel/60 px-3 text-sm text-slate-500 hover:border-line-strong sm:ml-6 lg:ml-10">
            <Search size={15} /> <span className="flex-1 text-left">Jump to…</span> <span className="hidden sm:inline"><Kbd>Ctrl K</Kbd></span>
          </button>
          <div className="ml-auto flex items-center gap-2 sm:gap-3">
            <div role="status" aria-live="polite" className={cn("hidden items-center gap-2 rounded-lg border px-2.5 py-1.5 text-xs sm:flex", connected ? "border-emerald-500/30 bg-emerald-500/5 text-emerald-300" : "border-red-500/40 bg-red-500/10 text-red-300")}>
              {connected ? <Wifi size={14} /> : <WifiOff size={14} />}
              <span className="font-medium">{connected ? "LIVE" : "OFFLINE"}</span>
              <span className="text-slate-400">· {online.size} online</span>
            </div>
            <button onClick={() => setPrefs({ sound: !prefs.sound })} title={prefs.sound ? "Mute alarms" : "Unmute alarms"} aria-label={prefs.sound ? "Mute alarms" : "Unmute alarms"} aria-pressed={!prefs.sound}
              className="grid h-9 w-9 place-items-center rounded-lg border border-line text-slate-300 hover:bg-white/5">
              {prefs.sound ? <Volume2 size={17} /> : <VolumeX size={17} className="text-slate-500" />}
            </button>
            <button onClick={() => setPrefs({ theme: prefs.theme === "dark" ? "light" : "dark" })} title={prefs.theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
              aria-label={prefs.theme === "dark" ? "Switch to light theme" : "Switch to dark theme"} className="grid h-9 w-9 place-items-center rounded-lg border border-line text-slate-300 hover:bg-white/5">
              {prefs.theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}
            </button>
            <AlertBell />
            <Clock />
          </div>
        </header>
        {!connected && (
          <div className="flex items-center gap-2 border-b border-red-500/30 bg-red-500/10 px-6 py-1.5 text-xs text-red-200">
            <WifiOff size={13} /> Connection to the server lost. Reconnecting automatically…
          </div>
        )}
        <main id="main" tabIndex={-1} className="min-h-0 flex-1 overflow-y-auto focus:outline-none print:overflow-visible"><div key={loc.pathname} className="animate-page-in">{children}</div></main>
      </div>
      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} />
    </div>
  );
}
