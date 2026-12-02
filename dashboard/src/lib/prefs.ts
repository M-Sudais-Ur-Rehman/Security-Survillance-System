// Operator preferences persisted in localStorage (Settings page).
import { useSyncExternalStore } from "react";

export interface Prefs {
  sound: boolean;              // play alarm for alerts
  soundMinSeverity: string;    // low | medium | high | critical
  desktopNotifications: boolean;
  toastMinSeverity: string;
  showSkeleton: boolean;       // draw pose keypoints on video
  showBoxes: boolean;
  gridColumns: 0 | 1 | 2 | 3 | 4; // 0 = auto
  mapTiles: "dark" | "streets" | "satellite";
  sensorHost: string;          // override for LAN host:port used in phone links
}

const DEFAULTS: Prefs = {
  sound: true, soundMinSeverity: "high", desktopNotifications: true, toastMinSeverity: "medium",
  showSkeleton: true, showBoxes: true, gridColumns: 0, mapTiles: "dark", sensorHost: "",
};
const KEY = "cc.prefs.v1";
let state: Prefs = { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY) || "{}") };
const subs = new Set<() => void>();

export const getPrefs = () => state;
export function setPrefs(p: Partial<Prefs>) {
  state = { ...state, ...p };
  localStorage.setItem(KEY, JSON.stringify(state));
  subs.forEach((f) => f());
}
export function usePrefs(): [Prefs, (p: Partial<Prefs>) => void] {
  const s = useSyncExternalStore((cb) => { subs.add(cb); return () => subs.delete(cb); }, getPrefs);
  return [s, setPrefs];
}
