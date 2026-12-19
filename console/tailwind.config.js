/** @type {import('tailwindcss').Config} */
export default {
  // hover styles only on devices that really hover: no sticky hover after a tap on touch screens
  future: { hoverOnlyWhenSupported: true },
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: { sans: ["Inter", "system-ui", "Segoe UI", "Roboto", "sans-serif"] },
      colors: {
        // the shell: a deep ink-indigo rather than a flat navy, so the violet accents sit in it naturally
        navy: { 950: "#080a1c", 900: "#0d1026", 850: "#121533", 800: "#191c40", 700: "#262a5c" },
        // one accent, indigo, with a violet partner used in gradients
        brand: {
          50: "#eef2ff", 100: "#e0e7ff", 200: "#c7d2fe", 300: "#a5b4fc", 400: "#818cf8",
          500: "#6366f1", 600: "#4f46e5", 700: "#4338ca", 800: "#3730a3", 900: "#312e81",
        },
        canvas: "#f6f7fb",
        line: "#e6e8f2",
        ink: { 900: "#0f1126", 800: "#1e2140", 700: "#3b3f5c", 600: "#4f5370", 500: "#6b6f8a", 400: "#9a9db3", 300: "#c9cbdb", 200: "#e3e4ee", 100: "#f0f1f7", 50: "#f8f8fc" },
      },
      boxShadow: {
        card: "0 1px 2px rgba(15,17,38,.04), 0 2px 10px -3px rgba(15,17,38,.07)",
        lift: "0 2px 4px rgba(15,17,38,.04), 0 14px 32px -10px rgba(79,70,229,.22)",
        glow: "0 6px 20px -6px rgba(99,102,241,.55)",
        inset: "inset 0 1px 0 rgba(255,255,255,.18)",
      },
      borderRadius: { xl: "12px", "2xl": "16px", "3xl": "22px" },
      backgroundImage: {
        "brand-gradient": "linear-gradient(135deg, #6366f1 0%, #8b5cf6 55%, #a855f7 100%)",
        "hero-gradient": "radial-gradient(120% 140% at 0% 0%, #4f46e5 0%, #3b2a9e 38%, #1b1a4d 75%, #121533 100%)",
      },
    },
  },
  plugins: [],
};
