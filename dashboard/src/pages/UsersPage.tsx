import { FormEvent, useState } from "react";
import { KeyRound, Shield, UserPlus, Users } from "lucide-react";
import { toast } from "sonner";
import { ApiError, patch, post, Role, User } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { useApi } from "@/lib/hooks";
import { Badge, Button, Card, Field, Input, Modal, PageHeader, Select, Switch, Table } from "@/components/ui";

const ROLE_INFO: Record<Role, { tone: "red" | "brand" | "slate"; text: string }> = {
  admin: { tone: "red", text: "Full control: users, devices, recordings deletion" },
  operator: { tone: "brand", text: "Monitor, acknowledge alerts, record, enrol people, edit rules" },
  viewer: { tone: "slate", text: "Read-only access to live views and history" },
};

export default function UsersPage() {
  const { user: me } = useAuth();
  const { data: users = [], setData, reload } = useApi<User[]>("/api/auth/users");
  const [open, setOpen] = useState(false);
  const [pw, setPw] = useState<User | null>(null);
  const [form, setForm] = useState({ username: "", password: "", role: "operator" });
  const [newPw, setNewPw] = useState("");

  async function add(e: FormEvent) {
    e.preventDefault();
    try { await post("/api/auth/users", form); toast.success(`User ${form.username} created`); setForm({ username: "", password: "", role: "operator" }); setOpen(false); reload(); }
    catch (err) { toast.error((err as Error).message); }
  }
  async function update(u: User, body: Partial<User> & { password?: string }) {
    try {
      const out = await patch<User>(`/api/auth/users/${u.id}`, body);
      setData(users.map((x) => (x.id === u.id ? out : x)));
      toast.success(body.password ? "Password changed" : "User updated");
    } catch (e) { toast.error((e as ApiError).status === 405 || (e as ApiError).status === 404 ? "Editing users needs the updated server" : (e as Error).message); }
  }

  return (
    <div className="p-4 lg:p-6">
      <PageHeader title="Users & Roles" subtitle="Who can access the command center and what they can do" icon={<Users size={20} />}
        actions={<Button variant="primary" onClick={() => setOpen(true)}><UserPlus size={15} /> Add user</Button>} />
      <div className="mb-5 grid gap-3 md:grid-cols-3">
        {(Object.keys(ROLE_INFO) as Role[]).map((r) => (
          <Card key={r} className="flex items-start gap-3 p-4">
            <Shield size={18} className="mt-0.5 text-brand" />
            <div><div className="flex items-center gap-2 font-medium capitalize text-white">{r} <span className="text-xs text-slate-500">{users.filter((u) => u.role === r).length}</span></div><div className="text-xs text-slate-400">{ROLE_INFO[r].text}</div></div>
          </Card>
        ))}
      </div>
      <Table>
        <thead><tr><th>User</th><th>Role</th><th>Active</th><th /></tr></thead>
        <tbody>
          {users.map((u) => (
            <tr key={u.id}>
              <td><div className="flex items-center gap-3"><div className="grid h-8 w-8 place-items-center rounded-full bg-gradient-to-br from-violet-500 to-brand-600 text-xs font-bold uppercase text-white">{u.username.slice(0, 2)}</div>
                <span className="font-medium text-slate-100">{u.username}</span>{u.id === me?.id && <Badge tone="brand">you</Badge>}</div></td>
              <td>
                <Select className="h-8 w-32 text-xs" value={u.role} disabled={u.id === me?.id} onChange={(e) => update(u, { role: e.target.value as Role })}>
                  <option value="admin">Admin</option><option value="operator">Operator</option><option value="viewer">Viewer</option>
                </Select>
              </td>
              <td><Switch checked={u.is_active} disabled={u.id === me?.id} onChange={(v) => update(u, { is_active: v })} /></td>
              <td className="text-right"><Button size="sm" variant="ghost" onClick={() => { setPw(u); setNewPw(""); }}><KeyRound size={13} /> Reset password</Button></td>
            </tr>
          ))}
        </tbody>
      </Table>

      <Modal open={open} onClose={() => setOpen(false)} title="Add user" footer={<><Button variant="ghost" onClick={() => setOpen(false)}>Cancel</Button><Button variant="primary" type="submit" form="user">Create</Button></>}>
        <form id="user" onSubmit={add} className="space-y-4">
          <Field label="Username"><Input required value={form.username} onChange={(e) => setForm({ ...form, username: e.target.value })} /></Field>
          <Field label="Password" hint="(min 8 characters)"><Input required minLength={8} type="password" value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} /></Field>
          <Field label="Role"><Select value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value })}><option value="admin">Admin</option><option value="operator">Operator</option><option value="viewer">Viewer</option></Select></Field>
          <p className="text-xs text-slate-500">{ROLE_INFO[form.role as Role].text}</p>
        </form>
      </Modal>
      <Modal open={!!pw} onClose={() => setPw(null)} title={`Reset password · ${pw?.username}`} footer={<><Button variant="ghost" onClick={() => setPw(null)}>Cancel</Button><Button variant="primary" disabled={newPw.length < 8} onClick={() => { update(pw!, { password: newPw }); setPw(null); }}>Set password</Button></>}>
        <Field label="New password" hint="(min 8 characters)"><Input type="password" autoFocus value={newPw} onChange={(e) => setNewPw(e.target.value)} /></Field>
      </Modal>
    </div>
  );
}
