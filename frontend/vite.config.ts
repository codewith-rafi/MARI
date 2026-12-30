import { cpSync, createReadStream, existsSync } from "node:fs";
import { dirname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import type { Plugin, ProxyOptions } from "vite";
import { defineConfig } from "vitest/config";

const root = dirname(fileURLToPath(import.meta.url));
const pdfjs = join(root, "node_modules", "pdfjs-dist");
const PDF_ASSETS = ["cmaps", "standard_fonts", "wasm", "iccs"];

/** pdf.js loads fonts, character maps and image decoders at run time. Serve them locally, so the app works offline. */
function pdfAssets(): Plugin {
  let outDir = "";
  return {
    name: "pdf-assets",
    configResolved(config) {
      outDir = join(config.root, config.build.outDir);
    },
    configureServer(server) {
      server.middlewares.use("/pdfjs", (request, response, next) => {
        const path = normalize(decodeURIComponent((request.url ?? "").split("?")[0] ?? "")).replace(/^[\\/]+/, "");
        const file = join(pdfjs, path);
        if (!PDF_ASSETS.includes(path.split(/[\\/]/)[0] ?? "") || !existsSync(file)) return next();
        if (file.endsWith(".wasm")) response.setHeader("Content-Type", "application/wasm");
        if (file.endsWith(".js")) response.setHeader("Content-Type", "text/javascript");
        createReadStream(file).on("error", next).pipe(response);
      });
    },
    closeBundle() {
      if (this.meta.watchMode || !existsSync(outDir)) return;
      for (const name of PDF_ASSETS) cpSync(join(pdfjs, name), join(outDir, "pdfjs", name), { recursive: true });
    },
  };
}

export default defineConfig(({ mode }) => {
  const sample = mode === "sample";
  // The address of the Python API. Requests are forwarded to it, so the browser only ever talks to one origin.
  const proxy: Record<string, ProxyOptions> = sample ? {} : { "/api": { target: process.env.MARI_API_URL ?? "http://127.0.0.1:8000" } };
  return {
    plugins: [react(), pdfAssets()],
    // Sample papers live outside public/, so an ordinary build cannot pick them up.
    publicDir: sample ? "sample/public" : "public",
    server: { host: "127.0.0.1", port: sample ? 5174 : 5173, strictPort: true, proxy },
    preview: { host: "127.0.0.1", port: 5173, strictPort: true, proxy },
    build: { outDir: sample ? "dist-sample" : "dist", emptyOutDir: true, chunkSizeWarningLimit: 900 },
    test: { environment: "jsdom", include: ["tests/**/*.test.{ts,tsx}"], setupFiles: ["tests/setup.ts"], css: false },
  };
});
