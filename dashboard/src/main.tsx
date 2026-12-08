import "./demo/mock";
import "./demo/siteplan";
import React from "react";
import ReactDOM from "react-dom/client";
import { HashRouter } from "react-router-dom";
import { Toaster } from "sonner";
import "leaflet/dist/leaflet.css";
import "./index.css";
import App from "./App";
import { AuthProvider } from "./lib/auth";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <HashRouter>
      <AuthProvider>
        <App />
        <div className="pointer-events-none fixed bottom-2 left-1/2 z-[9999] -translate-x-1/2 rounded-full bg-amber-500/90 px-3 py-1 text-[11px] font-semibold text-slate-950 shadow">Demo · simulated cameras &amp; sensors</div>
      </AuthProvider>
      <Toaster position="bottom-right" theme="dark" richColors={false} closeButton visibleToasts={5} />
    </HashRouter>
  </React.StrictMode>,
);
