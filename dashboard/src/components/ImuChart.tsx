import { Line, LineChart, ResponsiveContainer, Tooltip, YAxis } from "recharts";
import { useLive } from "../lib/live";

export default function ImuChart({ deviceId }: { deviceId: number }) {
  const data = useLive().imu[deviceId] || [];
  const last = data[data.length - 1];
  return (
    <div className="imu">
      <div className="imu-head">Wearable IMU · <b>{last?.state ?? "-"}</b> · |a| {last?.acc ?? "-"} m/s² · |ω| {last?.gyro ?? "-"} °/s</div>
      <ResponsiveContainer width="100%" height={90}>
        <LineChart data={data}>
          <YAxis yAxisId="a" hide domain={[0, 30]} />
          <YAxis yAxisId="g" hide orientation="right" />
          <Tooltip />
          <Line yAxisId="a" dataKey="acc" stroke="#38bdf8" dot={false} isAnimationActive={false} name="|a| m/s²" />
          <Line yAxisId="g" dataKey="gyro" stroke="#f59e0b" dot={false} isAnimationActive={false} name="|ω| °/s" />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
