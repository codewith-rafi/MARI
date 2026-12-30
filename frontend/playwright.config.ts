import { defineConfig } from "@playwright/test";

/**
 * Two targets: sample mode, and the production build against the real API with scripted agents (e2e/backend.py).
 * Uses the installed browser. Windows has Edge; set E2E_BROWSER=chrome to use Chrome.
 */
export default defineConfig({
  testDir: "e2e",
  timeout: 40_000,
  fullyParallel: true,
  reporter: "list",
  use: { channel: process.env.E2E_BROWSER ?? "msedge", viewport: { width: 1440, height: 900 }, trace: "retain-on-failure" },
  projects: [
    { name: "sample", testMatch: "sample.spec.ts", use: { baseURL: "http://127.0.0.1:5174" } },
    { name: "api", testMatch: "api.spec.ts", use: { baseURL: "http://127.0.0.1:5173" } },
  ],
  webServer: [
    { command: "npx vite --mode sample", url: "http://127.0.0.1:5174", reuseExistingServer: true },
    { command: "uv run python frontend/e2e/backend.py", cwd: "..", url: "http://127.0.0.1:8010/docs", reuseExistingServer: true, timeout: 60_000 },
    { command: "npx vite build && npx vite preview", url: "http://127.0.0.1:5173", env: { MARI_API_URL: "http://127.0.0.1:8010" }, reuseExistingServer: true, timeout: 60_000 },
  ],
});
