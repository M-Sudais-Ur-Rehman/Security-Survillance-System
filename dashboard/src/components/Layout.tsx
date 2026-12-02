import { ReactNode } from "react";
import { NavLink } from "react-router-dom";
import { useAuth } from "../lib/auth";
import { useLive } from "../lib/live";

const links = [
  ["/", "Live"], ["/map", "Map"], ["/alerts", "Alerts & Events"], ["/recordings", "Recordings"],
  ["/persons", "Persons"], ["/rules", "Rules & Zones"], ["/training", "Model training"], ["/devices", "Devices"],
];

export default function Layout({ children }: { children: ReactNode }) {
  const { user, logout } = useAuth();
  const { connected, online, events } = useLive();
  const unread = events.filter((e) => e.alert).length;
  return (
    <div className="shell">
      <aside>
        <h2>Command Center</h2>
        <nav>
          {links.map(([to, label]) => (
            <NavLink key={to} to={to} end>
              {label}{to === "/alerts" && unread > 0 && <span className="badge">{unread}</span>}
            </NavLink>
          ))}
          {user?.role === "admin" && <NavLink to="/users">Users</NavLink>}
        </nav>
        <div className="foot">
          <div><span className={`dot ${connected ? "ok" : "bad"}`} /> {connected ? "Live" : "Disconnected"} · {online.size} device(s)</div>
          <div>{user?.username} ({user?.role})</div>
          <button className="link" onClick={logout}>Log out</button>
        </div>
      </aside>
      <main>{children}</main>
    </div>
  );
}
