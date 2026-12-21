import { ReactNode, useEffect, useMemo } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import "./map.css"; // dark theme overrides, after Leaflet's own styles
import { Circle, CircleMarker, MapContainer, Marker, Polygon, Polyline, Popup, TileLayer, Tooltip, useMap } from "react-leaflet";
import { Device, EventRow, Geofence, parseTs } from "@/lib/api";
import { GpsPoint } from "@/lib/live";
import { usePrefs } from "@/lib/prefs";
import { deviceColor, sevStyle, titleCase } from "@/lib/utils";

export const TILES = {
  light: { url: "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", attr: "&copy; OpenStreetMap &copy; CARTO" },
  dark: { url: "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", attr: "&copy; OpenStreetMap &copy; CARTO" },
  streets: { url: "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", attr: "&copy; OpenStreetMap contributors" },
  satellite: { url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", attr: "Tiles &copy; Esri" },
};
export const DEFAULT_CENTER: [number, number] = [33.6844, 73.0479]; // Islamabad

function deviceIcon(color: string, online: boolean, heading?: number | null) {
  const arrow = heading != null && online
    ? `<div style="position:absolute;left:50%;top:50%;width:0;height:0;transform:translate(-50%,-50%) rotate(${heading}deg) translateY(-15px);border-left:5px solid transparent;border-right:5px solid transparent;border-bottom:8px solid ${color}"></div>` : "";
  return L.divIcon({
    className: "",
    iconSize: [22, 22],
    iconAnchor: [11, 11],
    html: `<div class="device-pin" style="width:22px;height:22px">${online ? `<div class="ring" style="background:${color}55"></div>` : ""}
      <div style="position:absolute;inset:0;border-radius:9999px;background:${online ? color : "#475569"};border:3px solid #0b1220;box-shadow:0 0 0 2px ${online ? color : "#475569"}66"></div>${arrow}</div>`,
  });
}

function FitTo({ points, once = true }: { points: [number, number][]; once?: boolean }) {
  const map = useMap();
  const key = once ? (points.length > 0 ? "has" : "none") : JSON.stringify(points);
  useEffect(() => {
    if (!points.length) return;
    if (points.length === 1) map.setView(points[0], Math.max(map.getZoom(), 17));
    else map.fitBounds(L.latLngBounds(points), { padding: [40, 40], maxZoom: 18 });
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
  return null;
}

export function FlyTo({ to }: { to: [number, number] | null }) {
  const map = useMap();
  useEffect(() => { if (to) map.flyTo(to, Math.max(map.getZoom(), 18), { duration: 0.8 }); }, [to?.[0], to?.[1]]); // eslint-disable-line react-hooks/exhaustive-deps
  return null;
}

export type FenceExt = Geofence & { radius_m?: number | null; center?: [number, number] | null; dwell_seconds?: number | null };

export default function MapView({
  devices, online, gps, fences = [], events = [], trails = true, children, className, fit = true, onDeviceClick, heading,
}: {
  devices: Device[]; online: Set<number>; gps: Record<number, GpsPoint[]>; fences?: FenceExt[]; events?: EventRow[];
  trails?: boolean; children?: ReactNode; className?: string; fit?: boolean; onDeviceClick?: (d: Device) => void; heading?: boolean;
}) {
  const [prefs] = usePrefs();
  // "Plain" basemap follows the app theme (light tiles on the light theme, dark tiles on the dark one).
  const plain = prefs.mapTiles === "light" || prefs.mapTiles === "dark" || !TILES[prefs.mapTiles];
  const tileKey = plain ? (prefs.theme === "dark" ? "dark" : "light") : prefs.mapTiles;
  const tile = TILES[tileKey];
  const positions = useMemo(() => devices.map((d) => {
    const trail = gps[d.id] || [];
    const last = trail[trail.length - 1];
    const pos: [number, number] | null = last ? [last.lat, last.lon] : d.last_lat != null && d.last_lon != null ? [d.last_lat, d.last_lon] : null;
    return { d, trail, last, pos };
  }), [devices, gps]);
  const fitPts = positions.filter((p) => p.pos).map((p) => p.pos!) as [number, number][];
  const firstEvent = events.find((e) => e.lat != null && e.lon != null);
  const center: [number, number] = fitPts[0] ?? (firstEvent ? [firstEvent.lat!, firstEvent.lon!] : DEFAULT_CENTER);

  return (
    <MapContainer center={center} zoom={firstEvent && !fitPts.length ? 18 : 16} className={className} style={{ height: "100%", width: "100%" }} zoomControl>
      <TileLayer key={tileKey} url={tile.url} attribution={tile.attr} maxZoom={20} />
      {fit && <FitTo points={fitPts} />}
      {fences.map((f) => {
        const color = f.mode === "inside" ? "#ef4444" : "#fbbf24";
        const style = { color, weight: 2, dashArray: "6 6", fillOpacity: 0.08 };
        const tip = <Tooltip sticky>{f.name} · alert when device is {f.mode}{f.dwell_seconds ? ` · dwell ${f.dwell_seconds}s` : ""}</Tooltip>;
        if (f.radius_m && f.center) return <Circle key={f.id} center={f.center} radius={f.radius_m} pathOptions={style}>{tip}</Circle>;
        return f.polygon?.length >= 3 ? <Polygon key={f.id} positions={f.polygon} pathOptions={style}>{tip}</Polygon> : null;
      })}
      {positions.map(({ d, trail, last, pos }) => {
        const color = deviceColor(d.id);
        const isOn = online.has(d.id);
        return (
          <div key={d.id}>
            {trails && trail.length > 1 && <Polyline positions={trail.map((p) => [p.lat, p.lon])} pathOptions={{ color, weight: 3, opacity: 0.75 }} />}
            {isOn && last?.accuracy && last.accuracy < 200 && pos && <Circle center={pos} radius={last.accuracy} pathOptions={{ color, weight: 1, fillOpacity: 0.06, opacity: 0.4 }} />}
            {pos && (
              <Marker position={pos} icon={deviceIcon(color, isOn, heading ? last?.heading : null)} eventHandlers={{ click: () => onDeviceClick?.(d) }}>
                <Tooltip direction="top" offset={[0, -12]} permanent={isOn}>{d.name}</Tooltip>
                {!onDeviceClick && (
                  <Popup>
                    <b>{d.name}</b><br />{isOn ? "Online" : "Offline"}
                    {last?.speed != null && <><br />Speed {(last.speed * 3.6).toFixed(1)} km/h</>}
                    {last?.accuracy != null && <><br />±{Math.round(last.accuracy)} m</>}
                  </Popup>
                )}
              </Marker>
            )}
          </div>
        );
      })}
      {events.filter((e) => e.lat != null && e.lon != null).map((e) => (
        <CircleMarker key={e.id} center={[e.lat!, e.lon!]} radius={6} pathOptions={{ color: sevStyle(e.severity).hex, fillOpacity: 0.9, weight: 2 }}>
          <Popup><b>{titleCase(e.type)}</b><br />{titleCase(e.category)} · {e.severity}<br />{parseTs(e.ts).toLocaleString()}</Popup>
        </CircleMarker>
      ))}
      {children}
    </MapContainer>
  );
}
