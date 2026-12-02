import { createContext, ReactNode, useContext, useEffect, useState } from "react";
import { api, getToken, User } from "./api";

interface AuthCtx { user: User | null; login: (u: string, p: string) => Promise<void>; logout: () => void }
const Ctx = createContext<AuthCtx>(null!);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    if (!getToken()) return setReady(true);
    api<User>("/api/auth/me").then(setUser).catch(() => localStorage.removeItem("token")).finally(() => setReady(true));
  }, []);

  async function login(username: string, password: string) {
    const res = await api<{ access_token: string; user: User }>("/api/auth/login", {
      method: "POST", body: new URLSearchParams({ username, password }),
    });
    localStorage.setItem("token", res.access_token);
    setUser(res.user);
  }
  function logout() { localStorage.removeItem("token"); setUser(null); }

  if (!ready) return null;
  return <Ctx.Provider value={{ user, login, logout }}>{children}</Ctx.Provider>;
}

export const useAuth = () => useContext(Ctx);
export const canOperate = (u: User | null) => u?.role === "admin" || u?.role === "operator";
