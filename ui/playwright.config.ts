import { defineConfig } from "@playwright/test";

// Small UI smoke suite: built view inside the TEST-ONLY AppBridge host harness.
// Uses an installed Chrome (channel "chrome"); run `npm run build` first.
export default defineConfig({
  testDir: "tests/e2e",
  timeout: 30_000,
  use: { channel: "chrome", headless: true },
  reporter: "line",
});
