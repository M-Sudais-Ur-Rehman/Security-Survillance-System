import { useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { CircleMarker, Polygon, Polyline, useMapEvents } from "react-leaflet";
import { Crosshair, History, Layers, MapPin, Pencil, Route as RouteIcon, Trash2, Undo2, X } from "lucide-react";
import { toast } from "sonner";
import { ApiError, del, EventRow, post, TrackPoint, api, timeAgo } from "@/lib/api";
import { canOperate, useAuth } from "@/lib/auth";
import { useApi } from "@/lib/hooks";
import { useLive } from "@/lib/live";
import { usePrefs } from "@/lib/prefs";
import { cn, deviceColor, titleCase } from "@/lib/utils";
import { Badge, Button, Card, Field, Input, Select, StatusDot, Switch, Tabs } from "@/components/ui";
import MapView, { FenceExt, FlyTo } from "@/components/MapView";

interface RouteRow { id: number; name: string; polyline: [number, number][]; corridor_m: number; enabled: boolean }

function DrawLayer({ points, setPoints, line }: { points: [number, number][]; setPoints: (p: [number, number][]) => void; line?: boolean }) {
  useMapEvents({ click: (e) => setPoints([...points, [+e.latlng.lat.toFixed(6), +e.latlng.lng.toFixed(6)]]) });
  return (
    <>
      {!line && points.length >= 3 && <Polygon positions={points} pathOptions={{ color: "#22d3ee", weight: 2, fillOpacity: 0.12 }} />}
      {line && points.length >= 2 && <Polyline positions={points} pathOptions={{ color: "#a78bfa", weight: 3 }} />}
      {!line && points.length === 2 && <Polyline positions={points} pathOptions={{ color: "#22d3ee", weight: 2 }} />}
      {points.map((p, i) => <CircleMarker key={i} center={p} radius={5} pathOptions={{ color: "#22d3ee", fillColor: "#020617", fillOpacity: 1, weight: 2 }} />)}
    </>
  );
}

export default function MapPage() {
  const { user } = useAuth();
  const devices = useLive((s) => s.devices);
  const online = useLive((s) => s.online);
  const gps = useLive((s) => s.gps);
  const liveEvents = useLive((s) => s.events);
  const [prefs, setPrefs] = usePrefs();
  const { data: fences = [], reload: reloadFences } = useApi<FenceExt[]>("/api/geofences");
  const since = useMemo(() => new Date(Date.now() - 24 * 3600e3).toISOString(), []);
  const { data: alertHist = [] } = useApi<EventRow[]>(`/api/events?alert=true&since=${encodeURIComponent(since)}&limit=300`);
  const [layers, setLayers] = useState({ trails: true, alerts: true, fences: true });
  const [params] = useSearchParams(); // ?lat=&lon= from an alert's "Show on map"
  const [fly, setFly] = useState<[number, number] | null>(params.get("lat") && params.get("lon") ? [+params.get("lat")!, +params.get("lon")!] : null);
  const [drawing, setDrawing] = useState(false);
  const [points, setPoints] = useState<[number, number][]>([]);
  const [fenceForm, setFenceForm] = useState({ name: "", mode: "inside" });
  const [history, setHistory] = useState<{ id: number; pts: TrackPoint[] } | null>(null);
  const [panel, setPanel] = useState<"units" | "zones" | "routes">("units");
  const { data: routes = [], error: routesErr, reload: reloadRoutes } = useApi<RouteRow[]>("/api/routes");
  const [routeForm, setRouteForm] = useState({ name: "", corridor_m: 30 });
  const drawingRoute = drawing && panel === "routes";

  const alerts = useMemo(() => {
    const ids = new Set(alertHist.map((e) => e.id));
    return [...liveEvents.filter((e) => e.alert && !ids.has(e.id)), ...alertHist];
  }, [alertHist, liveEvents]);

  async function saveFence() {
    if (points.length < 3) return toast.error("Click at least 3 points on the map");
    try {
      await post("/api/geofences", { name: fenceForm.name || `Zone ${fences.length + 1}`, mode: fenceForm.mode, polygon: points });
      toast.success("Geofence saved");
      setDrawing(false); setPoints([]); setFenceForm({ name: "", mode: "inside" }); reloadFences();
    } catch (e) { toast.error((e as Error).message); }
  }
  async function saveRoute() {
    if (points.length < 2) return toast.error("Click at least 2 points along the route");
    try {
      await post("/api/routes", { name: routeForm.name || `Route ${routes.length + 1}`, polyline: points, corridor_m: routeForm.corridor_m, enabled: true });
      toast.success("Patrol route saved"); setDrawing(false); setPoints([]); setRouteForm({ name: "", corridor_m: 30 }); reloadRoutes();
    } catch (e) { toast.error([404, 405].includes((e as ApiError).status) ? "Routes need the sensor-fusion update on the server" : (e as Error).message); }
  }
  async function removeFence(id: number) {
    await del(`/api/geofences/${id}`); toast("Geofence deleted"); reloadFences();
  }
  async function loadHistory(id: number) {
    if (history?.id === id) return setHistory(null);
    const pts = await api<TrackPoint[]>(`/api/devices/${id}/track?limit=3600`).catch(() => []);
    const valid = pts.filter((p) => p.lat != null);
    if (!valid.length) return toast("No stored GPS history for this device yet");
    setHistory({ id, pts: valid });
    setFly([valid[valid.length - 1].lat!, valid[valid.length - 1].lon!]);
  }

  return (
    <div className="relative flex h-full flex-col lg:h-[calc(100dvh-4rem)] lg:flex-row">
      <div className="relative min-h-[420px] flex-1">
        <MapView devices={devices} online={online} gps={gps} trails={layers.trails} fences={layers.fences ? fences : []} events={layers.alerts ? alerts : []} heading
          onDeviceClick={(d) => { const p = gps[d.id]?.at(-1); if (p) setFly([p.lat, p.lon]); else if (d.last_lat) setFly([d.last_lat, d.last_lon!]); }}>
          <FlyTo to={fly} />
          {drawing && <DrawLayer points={points} setPoints={setPoints} line={drawingRoute} />}
          {layers.fences && routes.filter((r) => r.enabled).map((r) => (
            <Polyline key={`r${r.id}`} positions={r.polyline} pathOptions={{ color: "#a78bfa", weight: Math.max(4, Math.min(30, r.corridor_m / 2)), opacity: 0.18, lineCap: "round" }} />
          ))}
          {layers.fences && routes.filter((r) => r.enabled).map((r) => (
            <Polyline key={`rc${r.id}`} positions={r.polyline} pathOptions={{ color: "#a78bfa", weight: 2, dashArray: "8 6" }} />
          ))}
          {history && <Polyline positions={history.pts.map((p) => [p.lat!, p.lon!])} pathOptions={{ color: deviceColor(history.id), weight: 2, dashArray: "4 6", opacity: 0.9 }} />}
        </MapView>
        {/* floating layer controls */}
        <div className="absolute right-3 top-3 z-[500] w-52 rounded-xl border border-line bg-bg-panel/95 p-3 shadow-xl backdrop-blur">
          <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400"><Layers size={13} /> Layers</div>
          <div className="space-y-2">
            <Switch checked={layers.trails} onChange={(v) => setLayers({ ...layers, trails: v })} label="Live trails" />
            <Switch checked={layers.alerts} onChange={(v) => setLayers({ ...layers, alerts: v })} label="Alert pins (24 h)" />
            <Switch checked={layers.fences} onChange={(v) => setLayers({ ...layers, fences: v })} label="Zones & routes" />
          </div>
          <Select className="mt-3 h-8 text-xs" value={prefs.mapTiles === "dark" ? "light" : prefs.mapTiles} onChange={(e) => setPrefs({ mapTiles: e.target.value as "light" })}>
            <option value="light">Plain basemap</option><option value="streets">Streets</option><option value="satellite">Satellite</option>
          </Select>
        </div>
        {drawing && (
          <div className="absolute left-1/2 top-3 z-[500] flex -translate-x-1/2 items-center gap-2 rounded-xl border border-brand/40 bg-bg-panel/95 px-3 py-2 text-sm shadow-glow backdrop-blur">
            <Pencil size={14} className="text-brand" /> Click on the map to add {drawingRoute ? "route waypoints" : "zone corners"} ({points.length})
            <Button size="sm" variant="ghost" aria-label="Undo last point" onClick={() => setPoints(points.slice(0, -1))} disabled={!points.length}><Undo2 size={13} /></Button>
          </div>
        )}
      </div>

      <aside className="flex w-full shrink-0 flex-col border-t border-line bg-bg-soft/80 lg:w-80 lg:border-l lg:border-t-0">
        <div className="border-b border-line p-3"><Tabs value={panel} onChange={(v) => { setPanel(v); setDrawing(false); setPoints([]); }} tabs={[{ value: "units", label: "Units", count: devices.length }, { value: "zones", label: "Zones", count: fences.length }, { value: "routes", label: "Routes", count: routes.length }]} /></div>
        {panel === "units" ? (
          <div className="flex-1 overflow-y-auto p-2">
            {devices.length === 0 && <div className="p-6 text-center text-sm text-slate-500">No devices registered.</div>}
            {devices.map((d) => {
              const p = gps[d.id]?.at(-1);
              const pos = p ? [p.lat, p.lon] : d.last_lat != null ? [d.last_lat, d.last_lon] : null;
              return (
                <div key={d.id} className="mb-1 rounded-lg border border-transparent p-2.5 hover:border-line hover:bg-white/[.02]">
                  <div className="flex items-center gap-2">
                    <StatusDot online={online.has(d.id)} />
                    <span className="h-2.5 w-2.5 rounded-full" style={{ background: deviceColor(d.id) }} />
                    <span className="flex-1 truncate text-sm font-medium text-slate-100">{d.name}</span>
                    <button disabled={!pos} onClick={() => pos && setFly(pos as [number, number])} title="Locate" aria-label={`Locate ${d.name}`} className="rounded p-1 text-slate-400 hover:bg-white/5 hover:text-brand disabled:opacity-30"><Crosshair size={15} /></button>
                    <button onClick={() => loadHistory(d.id)} title="Show stored history" aria-label={`Show stored history for ${d.name}`} className={cn("rounded p-1 hover:bg-white/5", history?.id === d.id ? "text-brand" : "text-slate-400")}><History size={15} /></button>
                  </div>
                  <div className="mt-1 pl-9 font-mono text-[11px] text-slate-500">
                    {pos ? `${(pos[0] as number).toFixed(5)}, ${(pos[1] as number).toFixed(5)}` : "no fix"}
                    {p?.speed != null && ` · ${(p.speed * 3.6).toFixed(1)} km/h`}
                    {p?.accuracy != null && ` · ±${Math.round(p.accuracy)} m`}
                    {!online.has(d.id) && d.last_seen && ` · seen ${timeAgo(d.last_seen)}`}
                  </div>
                </div>
              );
            })}
          </div>
        ) : panel === "routes" ? (
          <div className="flex-1 overflow-y-auto p-3">
            {routesErr ? <div className="p-4 text-center text-sm text-slate-500">Patrol routes arrive with the sensor-fusion server update.</div> : <>
              {canOperate(user) && (drawing ? (
                <Card className="mb-3 space-y-3 p-3">
                  <Field label="Route name"><Input value={routeForm.name} onChange={(e) => setRouteForm({ ...routeForm, name: e.target.value })} placeholder="e.g. Night perimeter" /></Field>
                  <Field label="Corridor width (m)" hint="alert when a unit strays further"><Input type="number" min={5} max={500} value={routeForm.corridor_m} onChange={(e) => setRouteForm({ ...routeForm, corridor_m: +e.target.value })} /></Field>
                  <div className="flex gap-2">
                    <Button variant="primary" size="sm" className="flex-1" onClick={saveRoute} disabled={points.length < 2}>Save route</Button>
                    <Button variant="ghost" size="sm" onClick={() => { setDrawing(false); setPoints([]); }}><X size={14} /> Cancel</Button>
                  </div>
                </Card>
              ) : <Button variant="primary" className="mb-3 w-full" onClick={() => { setDrawing(true); setPoints([]); }}><RouteIcon size={14} /> Draw patrol route</Button>)}
              {routes.length === 0 && !drawing && <div className="p-4 text-center text-sm text-slate-500">No patrol routes. Draw one to get route-deviation alerts for guards.</div>}
              {routes.map((r) => (
                <div key={r.id} className="mb-2 flex items-center gap-3 rounded-lg border border-line p-2.5">
                  <RouteIcon size={16} className="text-violet-400" aria-hidden />
                  <button className="min-w-0 flex-1 text-left" onClick={() => r.polyline[0] && setFly(r.polyline[0])}>
                    <div className="truncate text-sm text-slate-100">{r.name}</div>
                    <div className="text-[11px] text-slate-500">{r.polyline.length} waypoints · ±{r.corridor_m} m corridor</div>
                  </button>
                  {canOperate(user) && <button aria-label={`Delete route ${r.name}`} onClick={async () => { await del(`/api/routes/${r.id}`); toast("Route deleted"); reloadRoutes(); }} className="rounded p-1 text-slate-500 hover:bg-red-500/10 hover:text-red-300"><Trash2 size={14} /></button>}
                </div>
              ))}
            </>}
          </div>
        ) : (
          <div className="flex-1 overflow-y-auto p-3">
            {canOperate(user) && (
              drawing ? (
                <Card className="mb-3 space-y-3 p-3">
                  <Field label="Zone name"><Input value={fenceForm.name} onChange={(e) => setFenceForm({ ...fenceForm, name: e.target.value })} placeholder="e.g. Server room" /></Field>
                  <Field label="Alert when a device is">
                    <Select value={fenceForm.mode} onChange={(e) => setFenceForm({ ...fenceForm, mode: e.target.value })}>
                      <option value="inside">Inside the zone (restricted area)</option><option value="outside">Outside the zone (safe area)</option>
                    </Select>
                  </Field>
                  <div className="flex gap-2">
                    <Button variant="primary" size="sm" className="flex-1" onClick={saveFence} disabled={points.length < 3}>Save zone</Button>
                    <Button variant="ghost" size="sm" onClick={() => { setDrawing(false); setPoints([]); }}><X size={14} /> Cancel</Button>
                  </div>
                </Card>
              ) : <Button variant="primary" className="mb-3 w-full" onClick={() => { setDrawing(true); setPoints([]); }}><Pencil size={14} /> Draw new zone</Button>
            )}
            {fences.length === 0 && !drawing && <div className="p-4 text-center text-sm text-slate-500">No geofences yet. Draw one on the map to get alerts when a unit enters or leaves an area.</div>}
            {fences.map((f) => (
              <div key={f.id} className="mb-2 flex items-center gap-3 rounded-lg border border-line p-2.5">
                <MapPin size={16} className={f.mode === "inside" ? "text-red-400" : "text-amber-400"} />
                <button className="min-w-0 flex-1 text-left" onClick={() => { const c = f.center ?? f.polygon?.[0]; if (c) setFly(c as [number, number]); }}>
                  <div className="truncate text-sm text-slate-100">{f.name}</div>
                  <div className="text-[11px] text-slate-500">{f.radius_m ? `circle ${f.radius_m} m` : `${f.polygon.length} points`} · alert {f.mode}</div>
                </button>
                <Badge tone={f.mode === "inside" ? "red" : "amber"}>{titleCase(f.mode)}</Badge>
                {canOperate(user) && <button aria-label={`Delete zone ${f.name}`} onClick={() => removeFence(f.id)} className="rounded p-1 text-slate-500 hover:bg-red-500/10 hover:text-red-300"><Trash2 size={14} /></button>}
              </div>
            ))}
          </div>
        )}
      </aside>
    </div>
  );
}
