import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

// Relative base so the build works on any host path (GitHub Pages subpath, preview hosts).
export default defineConfig({
  base: "./",
  plugins: [react()],
  test: { environment: "node", include: ["src/**/*.test.ts"] },
});
