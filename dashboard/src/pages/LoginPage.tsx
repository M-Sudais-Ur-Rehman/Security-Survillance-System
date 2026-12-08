import { FormEvent, useState } from "react";
import { Activity, Eye, EyeOff, Lock, MapPinned, ScanFace, ShieldHalf, User } from "lucide-react";
import { useAuth } from "@/lib/auth";
import { Button } from "@/components/ui";

const FEATURES = [
  { icon: ScanFace, title: "Person & face recognition", text: "Watchlist matching on every camera in real time." },
  { icon: Activity, title: "Action & anomaly detection", text: "Falls, fights, loitering and interactions, fused with wearable IMU." },
  { icon: MapPinned, title: "Live GPS & geofencing", text: "Track every field unit on the map with zone breach alerts." },
];

export default function LoginPage() {
  const { login } = useAuth();
  const [username, setUsername] = useState(localStorage.getItem("lastUser") || "");
  const [password, setPassword] = useState("");
  const [show, setShow] = useState(false);
  const [remember, setRemember] = useState(true);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(""); setBusy(true);
    try { await login(username, password, remember); } catch (err) { setError((err as Error).message); } finally { setBusy(false); }
  }

  return (
    <div className="flex min-h-screen bg-bg">
      <div className="relative hidden flex-1 overflow-hidden border-r border-line lg:flex">
        <div className="absolute inset-0 bg-[radial-gradient(800px_500px_at_20%_20%,rgba(34,211,238,.18),transparent_60%),radial-gradient(700px_500px_at_90%_90%,rgba(139,92,246,.16),transparent_60%)]" />
        <div className="absolute inset-0 opacity-[.07]" style={{ backgroundImage: "linear-gradient(#94a3b8 1px,transparent 1px),linear-gradient(90deg,#94a3b8 1px,transparent 1px)", backgroundSize: "44px 44px" }} />
        {/* radar sweep: decorative, hidden from assistive tech */}
        <div aria-hidden className="pointer-events-none absolute -right-40 top-1/2 h-[560px] w-[560px] -translate-y-1/2 opacity-60">
          {[1, 0.75, 0.5, 0.25].map((k) => <div key={k} className="absolute rounded-full border border-brand/20" style={{ inset: `${(1 - k) * 50}%` }} />)}
          <div className="absolute inset-0 rounded-full animate-sweep" style={{ background: "conic-gradient(from 0deg, rgba(34,211,238,.35), rgba(34,211,238,0) 22%, transparent 100%)" }} />
          <div className="absolute left-1/2 top-0 h-full w-px bg-brand/15" /><div className="absolute left-0 top-1/2 h-px w-full bg-brand/15" />
          {[[30, 38, "#22d3ee"], [62, 24, "#fbbf24"], [44, 70, "#ef4444"], [72, 58, "#a78bfa"]].map(([x, y, c], i) => (
            <span key={i} className="absolute h-2 w-2 rounded-full" style={{ left: `${x}%`, top: `${y}%`, background: c as string, boxShadow: `0 0 12px ${c}` }}>
              <span className="absolute inset-0 animate-ping rounded-full" style={{ background: c as string, animationDelay: `${i * 0.6}s` }} />
            </span>
          ))}
        </div>
        <div className="relative z-10 flex w-full flex-col justify-between p-12">
          <div className="flex items-center gap-3">
            <div className="grid h-11 w-11 place-items-center rounded-xl bg-gradient-to-br from-brand-400 to-blue-600 text-slate-950 shadow-glow"><ShieldHalf size={24} strokeWidth={2.4} /></div>
            <div>
              <div className="text-lg font-bold tracking-wide text-white">SENTINEL</div>
              <div className="text-[11px] uppercase tracking-[.25em] text-slate-400">Security Command Center</div>
            </div>
          </div>
          <div className="max-w-lg">
            <h1 className="text-4xl font-semibold leading-tight tracking-tight text-white">
              One console for <span className="bg-gradient-to-r from-brand-400 to-violet-400 bg-clip-text text-transparent">cameras, wearables and GPS</span>.
            </h1>
            <p className="mt-4 text-slate-400">Multi-sensor surveillance with on-premise AI. Live video analytics, motion sensing and location intelligence, fused into a single operational picture.</p>
            <div className="mt-10 space-y-5">
              {FEATURES.map((f, i) => (
                <div key={f.title} className="flex gap-4 animate-rise" style={{ animationDelay: `${150 + i * 120}ms` }}>
                  <div className="grid h-10 w-10 shrink-0 place-items-center rounded-lg border border-brand/20 bg-brand/10 text-brand"><f.icon size={19} /></div>
                  <div><div className="font-medium text-slate-100">{f.title}</div><div className="text-sm text-slate-400">{f.text}</div></div>
                </div>
              ))}
            </div>
          </div>
          <div className="text-xs text-slate-600">On-premise deployment · data never leaves your network</div>
        </div>
      </div>

      <div className="flex flex-1 items-center justify-center p-6">
        <form onSubmit={submit} className="w-full max-w-sm animate-fade-in">
          <div className="mb-8 flex items-center gap-3 lg:hidden">
            <div className="grid h-10 w-10 place-items-center rounded-xl bg-gradient-to-br from-brand-400 to-blue-600 text-slate-950"><ShieldHalf size={22} /></div>
            <div className="text-lg font-bold tracking-wide text-white">SENTINEL</div>
          </div>
          <h2 className="text-2xl font-semibold text-white">Sign in</h2>
          <p className="mt-1 text-sm text-slate-400">Authorised personnel only. Activity is logged.</p>

          <div className="mt-8 space-y-4">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-400">Username</label>
              <div className="relative">
                <User size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" />
                <input value={username} onChange={(e) => setUsername(e.target.value)} autoFocus={!username} autoComplete="username" required
                  className="h-11 w-full rounded-lg border border-line-strong/70 bg-bg-soft pl-10 pr-3 text-sm text-white placeholder:text-slate-500 focus:border-brand/60 focus:outline-none focus:ring-2 focus:ring-brand/20" placeholder="admin" />
              </div>
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-400">Password</label>
              <div className="relative">
                <Lock size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" />
                <input type={show ? "text" : "password"} value={password} onChange={(e) => setPassword(e.target.value)} autoFocus={!!username} autoComplete="current-password" required
                  className="h-11 w-full rounded-lg border border-line-strong/70 bg-bg-soft pl-10 pr-10 text-sm text-white placeholder:text-slate-500 focus:border-brand/60 focus:outline-none focus:ring-2 focus:ring-brand/20" placeholder="••••••••" />
                <button type="button" onClick={() => setShow(!show)} className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-500 hover:text-slate-300">{show ? <EyeOff size={16} /> : <Eye size={16} />}</button>
              </div>
            </div>
            <label className="flex items-center gap-2 text-sm text-slate-400">
              <input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} className="h-4 w-4 rounded border-line-strong bg-bg-soft accent-cyan-400" /> Remember username
            </label>
            {error && <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-sm text-red-300">{error}</div>}
            <Button type="submit" variant="primary" size="lg" className="w-full" loading={busy}>Sign in</Button>
          </div>
          <p className="mt-8 text-center text-xs text-slate-600">First run: sign in with the admin account from backend/.env, then change the password.</p>
        </form>
      </div>
    </div>
  );
}
