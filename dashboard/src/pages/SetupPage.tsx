import { Link } from "react-router-dom";
import { ArrowRight, Check, Rocket } from "lucide-react";
import { useSetupSteps } from "@/lib/setup";
import { cn } from "@/lib/utils";
import { Badge, Button, Card, PageHeader } from "@/components/ui";

export default function SetupPage() {
  const { steps, done, total, complete } = useSetupSteps();
  const next = steps.find((s) => !s.done);
  localStorage.setItem("cc.setupSeen", "1");
  return (
    <div className="mx-auto max-w-4xl p-4 lg:p-6">
      <PageHeader title="Setup Guide" subtitle="Get the command center production-ready in a few minutes" icon={<Rocket size={20} />} />
      <Card className="mb-6 overflow-hidden">
        <div className="flex flex-wrap items-center gap-4 p-5">
          <div className="relative h-16 w-16">
            <svg viewBox="0 0 36 36" className="h-16 w-16 -rotate-90" aria-hidden><circle cx="18" cy="18" r="15.5" fill="none" stroke="#1e293b" strokeWidth="3" />
              <circle cx="18" cy="18" r="15.5" fill="none" stroke="#22d3ee" strokeWidth="3" strokeDasharray={`${(done / total) * 97.4} 97.4`} strokeLinecap="round" /></svg>
            <div className="absolute inset-0 grid place-items-center font-mono text-sm text-white">{done}/{total}</div>
          </div>
          <div className="flex-1">
            <div className="text-lg font-semibold text-white">{complete ? "You're all set" : `Next: ${next?.title}`}</div>
            <div className="text-sm text-slate-400">{complete ? "All required steps are done. Optional steps make the system more useful." : next?.text}</div>
          </div>
          {next && <Link to={next.to}><Button variant="primary">{next.cta} <ArrowRight size={15} /></Button></Link>}
        </div>
        <div className="h-1 bg-slate-800"><div className="h-full bg-gradient-to-r from-brand-500 to-violet-500 transition-all" style={{ width: `${(done / total) * 100}%` }} /></div>
      </Card>
      <ol className="space-y-3">
        {steps.map((s, i) => (
          <li key={s.id}>
            <Card className={cn("flex items-center gap-4 p-4", s.done && "opacity-70")}>
              <div className={cn("grid h-9 w-9 shrink-0 place-items-center rounded-full border text-sm font-semibold", s.done ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300" : "border-line-strong text-slate-400")}>
                {s.done ? <Check size={17} aria-label="done" /> : i + 1}
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2 font-medium text-white">{s.title}{s.optional && <Badge>optional</Badge>}</div>
                <div className="text-sm text-slate-400">{s.text}</div>
              </div>
              {!s.done && <Link to={s.to}><Button size="sm" variant="outline">{s.cta}</Button></Link>}
            </Card>
          </li>
        ))}
      </ol>
    </div>
  );
}
