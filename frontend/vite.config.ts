import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // The acoustics Developer View imports real backend and training source files (?raw).
    fs: { allow: ['..'] },
  },
});
