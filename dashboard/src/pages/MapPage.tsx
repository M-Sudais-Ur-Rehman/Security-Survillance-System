import { useEffect, useState } from "react";
import { CircleMarker, MapContainer, Polygon, Polyline, Popup, TileLayer } from "react-leaflet";
import { api, Device, Geofence } from "../lib/api";
import { useLive } from "../lib/live";
import { describe } from "../components/EventFeed";

const COLORS = ["#2563eb", "#16a34a", "#9333ea", "#ea580c", "#0891b2"];

export default function MapPage() {
  const { gps, events, online } = useLive();
  const [devices, setDevices] = useState<Device[]>([]);
  const [fences, setFences] = useState<Geofence[]>([]);
  useEffect(() => {
    api<Device[]>("/api/devices").then(setDevices);
    api<Geofence[]>("/api/geofences").then(setFences);
  }, []);

  const first = devices.find((d) => d.last_lat != null);
  const center: [number, number] = first ? [first.last_lat!, first.last_lon!] : [33.6844, 73.0479];

  return (
    <div className="map-page">
      <MapContainer center={center} zoom={17} style={{ height: "100%", width: "100%" }}>
        <TileLayer url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" attribution="&copy; OpenStreetMap contributors" />
        {fences.map((f) => (
          <Polygon key={f.id} positions={f.polygon} pathOptions={{ color: "#f59e0b", dashArray: "6" }}>
            <Popup>Geofence: {f.name} (alert when {f.mode})</Popup>
          </Polygon>
        ))}
        {devices.map((d, i) => {
          const trail = gps[d.id] || [];
          const last = trail[trail.length - 1] || (d.last_lat != null ? { lat: d.last_lat, lon: d.last_lon! } : null);
          const color = COLORS[i % COLORS.length];
          return (
            <div key={d.id}>
              {trail.length > 1 && <Polyline positions={trail.map((p) => [p.lat, p.lon])} pathOptions={{ color }} />}
              {last && (
                <CircleMarker center={[last.lat, last.lon]} radius={9} pathOptions={{ color, fillOpacity: online.has(d.id) ? 0.9 : 0.3 }}>
                  <Popup>{d.name} · {online.has(d.id) ? "online" : "offline"}</Popup>
                </CircleMarker>
              )}
            </div>
          );
        })}
        {events.filter((e) => e.alert && e.lat != null).map((e) => (
          <CircleMarker key={e.id} center={[e.lat!, e.lon!]} radius={6} pathOptions={{ color: "#dc2626", fillOpacity: 1 }}>
            <Popup>{describe(e)} · {e.severity}</Popup>
          </CircleMarker>
        ))}
      </MapContainer>
    </div>
  );
}
