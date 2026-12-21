// Colours come from CSS variables (src/theme.css) so one set of classes serves the light and dark themes.
const NAMES = ["slate", "gray", "zinc", "red", "orange", "amber", "yellow", "lime", "green", "emerald", "teal", "cyan", "sky", "blue", "indigo", "violet", "purple", "fuchsia", "pink", "rose"];
const SHADES = ["50", "100", "200", "300", "400", "500", "600", "700", "800", "900", "950"];
const v = (name) => `rgb(var(--c-${name}) / <alpha-value>)`;
const palette = Object.fromEntries(NAMES.map((n) => [n, Object.fromEntries(SHADES.map((s) => [s, v(`${n}-${s}`)]))]));

/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "Segoe UI", "Roboto", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "Consolas", "monospace"],
      },
      colors: {
        ...palette,
        white: v("white"),
        bg: { DEFAULT: v("bg"), soft: v("bg-soft"), panel: v("bg-panel"), raised: v("bg-raised") },
        line: { DEFAULT: v("line"), soft: v("line-soft"), strong: v("line-strong") },
        brand: { DEFAULT: v("brand"), 50: v("brand-50"), 400: v("brand-400"), 500: v("brand-500"), 600: v("brand-600"), 900: v("brand-900") },
      },
      boxShadow: {
        glow: "0 0 0 1px rgba(34,211,238,.25), 0 0 24px -4px rgba(34,211,238,.35)",
        danger: "0 0 0 1px rgba(244,63,94,.35), 0 0 18px -6px rgba(244,63,94,.35)",
      },
      keyframes: {
        "pulse-ring": { "0%": { transform: "scale(.9)", opacity: ".8" }, "100%": { transform: "scale(2.2)", opacity: "0" } },
        "slide-in": { from: { transform: "translateX(100%)" }, to: { transform: "translateX(0)" } },
        "fade-in": { from: { opacity: "0", transform: "translateY(4px)" }, to: { opacity: "1", transform: "none" } },
        rise: { from: { opacity: "0", transform: "translateY(10px) scale(.985)" }, to: { opacity: "1", transform: "none" } },
        "page-in": { from: { opacity: "0", transform: "translateY(6px)" }, to: { opacity: "1", transform: "none" } },
        shimmer: { "0%": { transform: "translateX(-100%)" }, "100%": { transform: "translateX(100%)" } },
        "alarm-flash": { "0%,100%": { boxShadow: "0 0 0 2px rgba(244,63,94,.6), 0 0 24px -8px rgba(244,63,94,.5)" }, "50%": { boxShadow: "0 0 0 1px rgba(244,63,94,.2), 0 0 8px -6px rgba(244,63,94,.2)" } },
        "pop-in": { "0%": { opacity: "0", transform: "scale(.92)" }, "100%": { opacity: "1", transform: "scale(1)" } },
        "sweep": { from: { transform: "rotate(0deg)" }, to: { transform: "rotate(360deg)" } },
        "row-in": { from: { opacity: "0", transform: "translateX(-8px)", backgroundColor: "rgba(34,211,238,.12)" }, to: { opacity: "1", transform: "none", backgroundColor: "transparent" } },
      },
      animation: {
        "pulse-ring": "pulse-ring 1.6s cubic-bezier(.2,.6,.4,1) infinite",
        "slide-in": "slide-in .22s ease-out",
        "fade-in": "fade-in .25s ease-out",
        rise: "rise .45s cubic-bezier(.2,.7,.2,1) both",
        "page-in": "page-in .35s cubic-bezier(.2,.7,.2,1) both",
        shimmer: "shimmer 2.2s ease-in-out infinite",
        "alarm-flash": "alarm-flash 1.2s ease-in-out 3",
        "pop-in": "pop-in .18s ease-out both",
        sweep: "sweep 4s linear infinite",
        "row-in": "row-in .8s ease-out both",
      },
    },
  },
  plugins: [],
};
