// Enrol specific people for face recognition (watchlist / staff / VIP).
import { FormEvent, useEffect, useState } from "react";
import { api, authUrl, Person } from "../lib/api";
import { canOperate, useAuth } from "../lib/auth";

export default function PersonsPage() {
  const { user } = useAuth();
  const [persons, setPersons] = useState<Person[]>([]);
  const [name, setName] = useState("");
  const [category, setCategory] = useState("watchlist");
  const [files, setFiles] = useState<FileList | null>(null);
  const [msg, setMsg] = useState("");
  const load = () => api<Person[]>("/api/persons").then(setPersons);
  useEffect(() => { load(); }, []);

  async function enroll(e: FormEvent) {
    e.preventDefault();
    if (!files?.length) return setMsg("Choose 1-5 face photos");
    const fd = new FormData();
    fd.set("name", name); fd.set("category", category);
    Array.from(files).forEach((f) => fd.append("photos", f));
    try {
      await api("/api/persons", { method: "POST", body: fd });
      setMsg(`Enrolled ${name}`); setName(""); load();
    } catch (err) { setMsg((err as Error).message); }
  }
  async function remove(id: number) { await api(`/api/persons/${id}`, { method: "DELETE" }); load(); }

  return (
    <div className="page">
      <h2>Persons of interest</h2>
      {canOperate(user) && (
        <form className="card row-form" onSubmit={enroll}>
          <input placeholder="Name" value={name} onChange={(e) => setName(e.target.value)} required />
          <select value={category} onChange={(e) => setCategory(e.target.value)}>
            <option value="watchlist">watchlist</option><option value="staff">staff</option><option value="vip">vip</option>
          </select>
          <input type="file" accept="image/*" multiple onChange={(e) => setFiles(e.target.files)} />
          <button>Enroll</button>
          {msg && <span className="muted">{msg}</span>}
        </form>
      )}
      <div className="cards">
        {persons.map((p) => (
          <div key={p.id} className="card person">
            {p.face_count > 0 && <img src={authUrl(`/api/persons/${p.id}/photo`)} />}
            <b>{p.name}</b>
            <span className="muted">{p.category} · {p.face_count} photo(s)</span>
            {canOperate(user) && <button className="link" onClick={() => remove(p.id)}>Remove</button>}
          </div>
        ))}
      </div>
    </div>
  );
}
