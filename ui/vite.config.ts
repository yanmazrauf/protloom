import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import { viteSingleFile } from "vite-plugin-singlefile";

// Builds one self-contained HTML file (no CDN, fonts or network) served by the MCP server
// as ui://protloom/analysis.html.
export default defineConfig({
  plugins: [react(), viteSingleFile()],
  build: {
    outDir: "../src/protloom/mcp/static",
    emptyOutDir: true,
    rollupOptions: { input: "analysis.html" },
  },
  test: { environment: "jsdom", include: ["tests/**/*.test.tsx"] },
});
