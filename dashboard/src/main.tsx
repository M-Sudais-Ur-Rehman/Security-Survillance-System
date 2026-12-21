import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { Toaster } from "sonner";
import { usePrefs } from "./lib/prefs";
import "./index.css";
import App from "./App";
import { AuthProvider } from "./lib/auth";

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
