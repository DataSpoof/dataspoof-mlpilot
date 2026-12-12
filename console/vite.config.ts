import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The build goes into the Python package so the Hub serves it (mlpilot/hub/web); `npm run dev`
// proxies the API to a Hub on :8080 (`mlpilot hub serve`).
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "../mlpilot/hub/web",
    emptyOutDir: true,
    assetsDir: "static",
    modulePreload: { polyfill: false }, // the Hub's CSP allows no inline scripts
    chunkSizeWarningLimit: 1500,
  },
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8080", "/health": "http://127.0.0.1:8080" } },
});
