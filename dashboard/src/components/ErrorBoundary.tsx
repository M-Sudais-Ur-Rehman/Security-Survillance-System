import { Component, ReactNode } from "react";
import { AlertOctagon, RefreshCw } from "lucide-react";

/** Keeps one broken page from blanking the whole command center. */
export default class ErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) { return { error }; }
  componentDidCatch(error: Error) {
    console.error("Page crashed:", error);
    // a page's code file from an older version (the app was updated while this tab was open): reload once
    if (/dynamically imported module|Importing a module script failed|Failed to fetch|MIME type/i.test(error?.message ?? "")
        && !sessionStorage.getItem("cc.chunkReload")) {
      sessionStorage.setItem("cc.chunkReload", "1");
      location.reload();
    }
  }
  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div role="alert" className="m-6 flex flex-col items-center rounded-xl border border-red-500/30 bg-red-500/5 p-10 text-center">
        <AlertOctagon size={30} className="text-red-400" aria-hidden />
        <h2 className="mt-3 text-lg font-semibold text-white">This page hit an error</h2>
        <p className="mt-1 max-w-lg text-sm text-slate-400">The rest of the command center keeps running. Live alerts still arrive.</p>
        <pre className="mt-3 max-w-lg overflow-x-auto rounded bg-black/40 px-3 py-2 text-left font-mono text-xs text-red-200">{this.state.error.message}</pre>
        <button onClick={() => this.setState({ error: null })} className="mt-4 inline-flex items-center gap-2 rounded-lg border border-line-strong px-4 py-2 text-sm text-slate-200 hover:bg-white/5"><RefreshCw size={14} /> Try again</button>
      </div>
    );
  }
}
