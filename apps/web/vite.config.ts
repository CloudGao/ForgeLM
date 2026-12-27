import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  build: { outDir: "dist-v2" },
  server: {
    port: 5174,
    strictPort: true,
    proxy: {
      "/api":
        "http://127.0.0.1:" +
        (loadEnv("development", ".", "LLM_PLATFORM_").LLM_PLATFORM_API_PORT ??
          "8100"),
    },
  },
});
