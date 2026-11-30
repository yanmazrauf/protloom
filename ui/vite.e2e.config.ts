import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

// Builds the TEST-ONLY host harness used by the Playwright smoke suite.
export default defineConfig({
  root: "tests/e2e",
  plugins: [viteSingleFile()],
  build: { outDir: "dist", emptyOutDir: true, rollupOptions: { input: "tests/e2e/host.html" } },
});
