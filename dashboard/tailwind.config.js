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
        bg: { DEFAULT: "#070b14", soft: "#0b1220", panel: "#0f172a", raised: "#131d33" },
        line: { DEFAULT: "#1e293b", soft: "#172033", strong: "#334155" },
        brand: { DEFAULT: "#22d3ee", 50: "#ecfeff", 400: "#22d3ee", 500: "#06b6d4", 600: "#0891b2", 900: "#164e63" },
      },
      boxShadow: {
        glow: "0 0 0 1px rgba(34,211,238,.25), 0 0 24px -4px rgba(34,211,238,.35)",
        danger: "0 0 0 1px rgba(239,68,68,.45), 0 0 28px -4px rgba(239,68,68,.55)",
      },
      keyframes: {
        "pulse-ring": { "0%": { transform: "scale(.9)", opacity: ".8" }, "100%": { transform: "scale(2.2)", opacity: "0" } },
        "slide-in": { from: { transform: "translateX(100%)" }, to: { transform: "translateX(0)" } },
        "fade-in": { from: { opacity: "0", transform: "translateY(4px)" }, to: { opacity: "1", transform: "none" } },
        rise: { from: { opacity: "0", transform: "translateY(10px) scale(.985)" }, to: { opacity: "1", transform: "none" } },
        "page-in": { from: { opacity: "0", transform: "translateY(6px)" }, to: { opacity: "1", transform: "none" } },
        shimmer: { "0%": { transform: "translateX(-100%)" }, "100%": { transform: "translateX(100%)" } },
        "alarm-flash": { "0%,100%": { boxShadow: "0 0 0 2px rgba(239,68,68,.9), 0 0 40px -6px rgba(239,68,68,.8)" }, "50%": { boxShadow: "0 0 0 1px rgba(239,68,68,.3), 0 0 12px -6px rgba(239,68,68,.3)" } },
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
        "alarm-flash": "alarm-flash 1s ease-in-out infinite",
        "pop-in": "pop-in .18s ease-out both",
        sweep: "sweep 4s linear infinite",
        "row-in": "row-in .8s ease-out both",
      },
    },
  },
  plugins: [],
};
