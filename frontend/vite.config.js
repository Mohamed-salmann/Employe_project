import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Dev server proxies API + media to the FastAPI backend on :8000.
// Production build (dist/) is served directly by FastAPI from "/".
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/media': 'http://127.0.0.1:8000',
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
})
