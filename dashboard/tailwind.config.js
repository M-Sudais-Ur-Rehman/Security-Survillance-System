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
      },
      animation: {
        "pulse-ring": "pulse-ring 1.6s cubic-bezier(.2,.6,.4,1) infinite",
        "slide-in": "slide-in .22s ease-out",
        "fade-in": "fade-in .25s ease-out",
      },
    },
  },
  plugins: [],
};
