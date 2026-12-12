/** @type {import('tailwindcss').Config} */
export default {
  // hover styles only on devices that really hover: no sticky hover after a tap on touch screens
  future: { hoverOnlyWhenSupported: true },
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: { sans: ["Inter", "system-ui", "Segoe UI", "Roboto", "sans-serif"] },
      colors: {
        navy: { 950: "#070e24", 900: "#0b1634", 850: "#0e1b3f", 800: "#13224d", 700: "#1c2e60" },
        brand: { 50: "#eef4ff", 100: "#dbe7ff", 500: "#3b6ff6", 600: "#2563eb", 700: "#1d4fd8" },
        canvas: "#f4f6fb",
        line: "#e6eaf2",
        ink: { 900: "#0f172a", 800: "#1e293b", 700: "#334155", 600: "#475569", 500: "#64748b", 400: "#94a3b8", 300: "#cbd5e1", 200: "#e2e8f0", 100: "#f1f5f9", 50: "#f8fafc" },
      },
      boxShadow: { card: "0 1px 2px rgba(16,24,40,.04), 0 1px 3px rgba(16,24,40,.06)" },
      borderRadius: { xl: "12px" },
    },
  },
  plugins: [],
};
