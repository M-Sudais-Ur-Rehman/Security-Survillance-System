import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { Toaster } from "sonner";
import { usePrefs } from "./lib/prefs";
import "./index.css";
import App from "./App";
import { AuthProvider } from "./lib/auth";

// After an update, a page opened before it asks for code files that no longer exist. Reload once to get the
// current version instead of showing an error (sessionStorage stops a reload loop).
window.addEventListener("vite:preloadError", (e) => {
  if (sessionStorage.getItem("cc.chunkReload")) return;
  sessionStorage.setItem("cc.chunkReload", "1");
  e.preventDefault();
  location.reload();
});
window.addEventListener("load", () => setTimeout(() => sessionStorage.removeItem("cc.chunkReload"), 10000));

function ThemedToaster() {
  const [prefs] = usePrefs();
  return <Toaster position="bottom-right" theme={prefs.theme === "dark" ? "dark" : "light"} richColors={false} closeButton visibleToasts={4} />;
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <BrowserRouter>
      <AuthProvider>
        <App />
      </AuthProvider>
      <ThemedToaster />
    </BrowserRouter>
  </React.StrictMode>,
);
