import type { NextConfig } from "next";

const api = process.env.DOCMIND_API ?? "http://localhost:8000";
const dev = process.env.NODE_ENV === "development";

// Production is a static export that FastAPI serves from the same origin (no Node server,
// no CORS). In development, `next dev` proxies API calls to a running uvicorn instead.
const config: NextConfig = dev
  ? {
      async rewrites() {
        return ["health", "stats", "ingest", "query", "chat", "documents"].flatMap((route) => [
          { source: `/${route}`, destination: `${api}/${route}` },
          { source: `/${route}/:path*`, destination: `${api}/${route}/:path*` },
        ]);
      },
    }
  : { output: "export" };

export default config;
