// Generated alarm tones via WebAudio (no audio files to ship).
let ctx: AudioContext | null = null;
function ac() {
  if (!ctx) ctx = new (window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext)();
  if (ctx.state === "suspended") ctx.resume();
  return ctx;
}
function tone(freq: number, start: number, dur: number, type: OscillatorType = "sine", gain = 0.18) {
  const c = ac();
  const o = c.createOscillator();
  const g = c.createGain();
  o.type = type;
  o.frequency.value = freq;
  g.gain.setValueAtTime(0, c.currentTime + start);
  g.gain.linearRampToValueAtTime(gain, c.currentTime + start + 0.01);
  g.gain.exponentialRampToValueAtTime(0.0001, c.currentTime + start + dur);
  o.connect(g).connect(c.destination);
  o.start(c.currentTime + start);
  o.stop(c.currentTime + start + dur + 0.05);
}
let last = 0;
export function playAlert(severity: string) {
  const now = Date.now();
  if (now - last < 1500) return; // don't stack alarms during bursts
  last = now;
  try {
    if (severity === "critical") {
      for (let i = 0; i < 3; i++) { tone(880, i * 0.32, 0.14, "square", 0.12); tone(660, i * 0.32 + 0.15, 0.14, "square", 0.12); }
    } else if (severity === "high") {
      tone(784, 0, 0.18, "triangle"); tone(988, 0.2, 0.22, "triangle");
    } else {
      tone(660, 0, 0.15);
    }
  } catch { /* audio blocked until first user gesture */ }
}
/** Call from a click handler once so browsers allow audio later. */
export const unlockAudio = () => { try { ac(); } catch { /* ignore */ } };
