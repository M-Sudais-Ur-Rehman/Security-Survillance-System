import { createContext, ReactNode, useContext, useEffect, useState } from "react";
import { api, getToken, User } from "./api";

interface AuthCtx { user: User | null; login: (u: string, p: string, remember?: boolean) => Promise<void>; logout: () => void }
const Ctx = createContext<AuthCtx>(null!);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    // AUTH_DISABLED on the server: sign in automatically, no login page
    const auto = () => api<{ access_token: string; user: User }>("/api/auth/auto", { method: "POST" })
      .then((res) => { localStorage.setItem("token", res.access_token); setUser(res.user); })
      .catch(() => { /* login required */ });
    if (!getToken()) { auto().finally(() => setReady(true)); return; }
    api<User>("/api/auth/me").then(setUser)
      .catch(() => { localStorage.removeItem("token"); return auto(); })
      .finally(() => setReady(true));
  }, []);

  async function login(username: string, password: string, remember = true) {
    const res = await api<{ access_token: string; user: User }>("/api/auth/login", {
      method: "POST", body: new URLSearchParams({ username, password }),
    });
    localStorage.setItem("token", res.access_token);
    if (remember) localStorage.setItem("lastUser", username); else localStorage.removeItem("lastUser");
    setUser(res.user);
  }
  function logout() { localStorage.removeItem("token"); setUser(null); }

  if (!ready) {
    return (
      <div className="grid h-screen place-items-center bg-bg">
        <div className="h-10 w-10 animate-spin rounded-full border-2 border-brand/30 border-t-brand" />
      </div>
    );
  }
  return <Ctx.Provider value={{ user, login, logout }}>{children}</Ctx.Provider>;
}

export const useAuth = () => useContext(Ctx);
export const canOperate = (u: User | null) => u?.role === "admin" || u?.role === "operator";
export const isAdmin = (u: User | null) => u?.role === "admin";
