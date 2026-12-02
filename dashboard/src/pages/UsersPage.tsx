import { FormEvent, useEffect, useState } from "react";
import { api, User } from "../lib/api";

export default function UsersPage() {
  const [users, setUsers] = useState<User[]>([]);
  const [form, setForm] = useState({ username: "", password: "", role: "operator" });
  const [error, setError] = useState("");
  const load = () => api<User[]>("/api/auth/users").then(setUsers);
  useEffect(() => { load(); }, []);

  async function add(e: FormEvent) {
    e.preventDefault();
    setError("");
    try { await api("/api/auth/users", { method: "POST", body: JSON.stringify(form) }); setForm({ username: "", password: "", role: "operator" }); load(); }
    catch (err) { setError((err as Error).message); }
  }

  return (
    <div className="page">
      <h2>Users</h2>
      <form className="card row-form" onSubmit={add}>
        <input placeholder="Username" value={form.username} onChange={(e) => setForm({ ...form, username: e.target.value })} required />
        <input placeholder="Password" type="password" value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} required />
        <select value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value })}>
          <option value="admin">admin</option><option value="operator">operator</option><option value="viewer">viewer</option>
        </select>
        <button>Add user</button>
        {error && <span className="error">{error}</span>}
      </form>
      <table>
        <thead><tr><th>Username</th><th>Role</th><th>Active</th></tr></thead>
        <tbody>{users.map((u) => <tr key={u.id}><td>{u.username}</td><td>{u.role}</td><td>{u.is_active ? "yes" : "no"}</td></tr>)}</tbody>
      </table>
    </div>
  );
}
