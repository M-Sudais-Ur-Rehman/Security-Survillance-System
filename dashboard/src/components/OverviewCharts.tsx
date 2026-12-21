// Overview charts, loaded on demand so the charting library is not part of the first page load.
import { Bar, BarChart, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

const tooltipStyle = { background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8, fontSize: 12 };

export function HourlyChart({ data }: { data: { label: string; events: number; alerts: number }[] }) {
  return (
    <ResponsiveContainer>
      <BarChart data={data} margin={{ left: -20, right: 8, top: 8 }}>
        <XAxis dataKey="label" tick={{ fill: "#64748b", fontSize: 10 }} stroke="#1e293b" interval={2} />
        <YAxis tick={{ fill: "#64748b", fontSize: 10 }} stroke="#1e293b" allowDecimals={false} />
        <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "rgba(255,255,255,.03)" }} />
        <Bar dataKey="events" stackId="a" fill="#22d3ee" fillOpacity={0.7} name="Events" isAnimationActive={false} />
        <Bar dataKey="alerts" stackId="a" fill="#f59e0b" radius={[3, 3, 0, 0]} name="Alerts" isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function CategoryPie({ data, colors }: { data: { name: string; value: number }[]; colors: Record<string, string> }) {
  return (
    <ResponsiveContainer>
      <PieChart>
        <Pie data={data} dataKey="value" nameKey="name" innerRadius={42} outerRadius={68} paddingAngle={2} stroke="none" isAnimationActive={false}>
          {data.map((c) => <Cell key={c.name} fill={colors[c.name] ?? "#64748b"} />)}
        </Pie>
        <Tooltip contentStyle={tooltipStyle} />
      </PieChart>
    </ResponsiveContainer>
  );
}

export default { HourlyChart, CategoryPie };
