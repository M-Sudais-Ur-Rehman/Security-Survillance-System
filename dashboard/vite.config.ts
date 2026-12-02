import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server proxies the API and WebSockets to the FastAPI backend.
// Backend runs with HTTPS (mkcert); set VITE_BACKEND=http://localhost:8000 if you run it without TLS.
const backend = process.env.VITE_BACKEND || "https://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: backend, changeOrigin: true, secure: false },
      "/ws": { target: backend.replace(/^http/, "ws"), ws: true, changeOrigin: true, secure: false },
    },
  },
});
