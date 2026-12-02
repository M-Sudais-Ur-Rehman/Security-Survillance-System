import { useEffect, useState } from "react";
import EventFeed from "../components/EventFeed";
import ImuChart from "../components/ImuChart";
import VideoTile from "../components/VideoTile";
import { api, Device } from "../lib/api";
import { useLive } from "../lib/live";

export default function LivePage() {
  const [devices, setDevices] = useState<Device[]>([]);
  const { online } = useLive();
  useEffect(() => { api<Device[]>("/api/devices").then(setDevices); }, [online.size]);
  const live = devices.filter((d) => online.has(d.id));

  return (
    <div className="live">
      <section className="grid">
        {live.length === 0 && (
          <div className="card muted">No phones are streaming. Register one on the Devices page and open its sensor link on the phone.</div>
        )}
        {live.map((d) => (
          <div key={d.id} className="device">
            <VideoTile deviceId={d.id} name={d.name} />
            <ImuChart deviceId={d.id} />
          </div>
        ))}
      </section>
      <aside className="side">
        <h3>Live alerts & events</h3>
        <EventFeed />
      </aside>
    </div>
  );
}
