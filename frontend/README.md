# Frontend

React 19 + TypeScript + Vite app for the Tunisia House Price Predictor. See the [root README](../README.md) for how it fits with the API.

```bash
npm install
npm run dev      # http://localhost:5173
npm run lint
npm test         # vitest + Testing Library in jsdom
npm run build
```

In dev the app calls `VITE_API_URL` (for example `http://localhost:8000/api/v1`). Production builds call `/api/v1` on their own origin, which `vercel.json` rewrites to the API.
