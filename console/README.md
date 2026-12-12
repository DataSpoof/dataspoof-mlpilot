# MLPilot Console (web app)

The enterprise web interface of the MLPilot Hub, built with React 18, TypeScript, Vite, Tailwind CSS,
TanStack Query, React Router and Recharts.

```bash
npm install
npm run dev      # http://localhost:5173 , proxies /api to a Hub on 127.0.0.1:8080 (`mlpilot hub serve`)
npm run build    # tsc --noEmit, then a production build into ../mlpilot/hub/web (served by the Hub at /)
```

## Layout

- `src/lib/`: the API client (Bearer token in sessionStorage), the workspace context and formatters.
- `src/components/`: the shell (sidebar, top bar, search, notifications), the UI kit, charts and deployment
  widgets.
- `src/pages/`: one file per screen.

The API behind the screens is `mlpilot/hub/console_api`. See [the guide](../docs/guide/console.md) for where
every number comes from.
