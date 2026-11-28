// The browser only talks to this app; /api/* is proxied to the FastAPI service,
// so the API needs no CORS settings and its address is not exposed to the page.
const API_URL = process.env.API_URL ?? "http://localhost:8000";

/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "standalone",
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API_URL}/:path*` }];
  },
};

export default nextConfig;
