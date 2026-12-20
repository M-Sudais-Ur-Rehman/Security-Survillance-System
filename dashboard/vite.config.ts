import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath, URL } from "node:url";

// Dev server proxies the API and WebSockets to the FastAPI backend.
// Backend runs with HTTPS (mkcert); set VITE_BACKEND=http://localhost:8000 if you run it without TLS.
const backend = process.env.VITE_BACKEND || "https://localhost:8000";

export default defineConfig({
  plugins: [react()],
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  server: {
    host: true, // reachable from phones / other PCs on the LAN
    port: 5173,
    proxy: {
      "/api": { target: backend, changeOrigin: true, secure: false },
      "/ws": { target: backend.replace(/^http/, "ws"), ws: true, changeOrigin: true, secure: false },
      // regex so the dashboard's own /sensors page is not proxied to the phone page
      "^/sensor(/|$)": { target: backend, changeOrigin: true, secure: false },
    },
  },
  build: {
    chunkSizeWarningLimit: 1200,
    rollupOptions: {
      output: {
        // Function form: the object form also moved small shared helpers (clsx) into the charts chunk, which
        // made the 430 kB charting library part of the very first page load.
        manualChunks(id) {
          if (!id.includes("node_modules")) return undefined;
          if (/node_modules\/(recharts|d3-|victory-vendor|lodash|recharts-scale|decimal\.js-light|eventemitter3|react-smooth|fast-equals|internmap|tiny-invariant)/.test(id)) return "charts";
          if (/node_modules\/(leaflet|react-leaflet|@react-leaflet)/.test(id)) return "map";
          if (/node_modules\/(react|react-dom|react-router|react-router-dom|@remix-run|scheduler|clsx|tailwind-merge)\//.test(id)) return "react";
          return undefined;
        },
      },
    },
  },
});
