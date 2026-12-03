import { Area, AreaChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useLive } from "@/lib/live";

const tooltipStyle = { background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8, fontSize: 12 };
const fmtT = (t: number) => new Date(t).toLocaleTimeString([], { hour12: false, minute: "2-digit", second: "2-digit" });

/** Compact magnitude chart (|a| and |ω|). */
export default function ImuChart({ deviceId, height = 90 }: { deviceId: number; height?: number }) {
  const data = useLive((s) => s.imu[deviceId]) || [];
  return (
    <ResponsiveContainer width="100%" height={height}>
      <AreaChart data={data} margin={{ top: 4, right: 0, bottom: 0, left: 0 }}>
        <defs>
          <linearGradient id={`acc${deviceId}`} x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#22d3ee" stopOpacity={0.35} /><stop offset="100%" stopColor="#22d3ee" stopOpacity={0} /></linearGradient>
        </defs>
        <YAxis yAxisId="a" hide domain={[0, "auto"]} />
        <YAxis yAxisId="g" hide orientation="right" />
        <Tooltip contentStyle={tooltipStyle} labelFormatter={(_, p) => (p?.[0] ? fmtT(p[0].payload.t) : "")} />
        <Area yAxisId="a" dataKey="acc" stroke="#22d3ee" fill={`url(#acc${deviceId})`} strokeWidth={1.6} dot={false} isAnimationActive={false} name="|a| m/s²" />
        <Area yAxisId="g" dataKey="gyro" stroke="#fbbf24" fill="transparent" strokeWidth={1.3} dot={false} isAnimationActive={false} name="|ω| °/s" />
      </AreaChart>
    </ResponsiveContainer>
  );
}

/** Three-axis chart for raw accelerometer or gyroscope components (shown when the phone sends them). */
export function AxisChart({ deviceId, kind, height = 160 }: { deviceId: number; kind: "acc" | "gyro"; height?: number }) {
  const data = useLive((s) => s.imu[deviceId]) || [];
  const keys = kind === "acc" ? ["ax", "ay", "az"] : ["gx", "gy", "gz"];
  const has = data.some((d) => d[keys[0] as "ax"] != null);
  const series = has ? keys : [kind];
  const colors = ["#f87171", "#4ade80", "#60a5fa"];
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -18 }}>
        <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
        <XAxis dataKey="t" tickFormatter={fmtT} tick={{ fill: "#64748b", fontSize: 10 }} stroke="#1e293b" minTickGap={40} />
        <YAxis tick={{ fill: "#64748b", fontSize: 10 }} stroke="#1e293b" />
        <Tooltip contentStyle={tooltipStyle} labelFormatter={(t) => fmtT(t as number)} />
        {series.map((k, i) => <Line key={k} dataKey={k} stroke={has ? colors[i] : kind === "acc" ? "#22d3ee" : "#fbbf24"} strokeWidth={1.5} dot={false} isAnimationActive={false} name={k} />)}
      </LineChart>
    </ResponsiveContainer>
  );
}
