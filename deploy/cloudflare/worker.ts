/**
 * Optional Cloudflare Worker edge gateway template for AD.ADDER.
 * Proxies /health and /api/* requests to an origin FastAPI backend configured
 * via BACKEND_ORIGIN secret/variable (never hardcoded).
 */

export interface Env {
  BACKEND_ORIGIN: string;
  GATEWAY_BEARER_TOKEN?: string;
}

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
};

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    if (!env.BACKEND_ORIGIN) {
      return Response.json(
        { error: "BACKEND_ORIGIN is not configured on Worker environment." },
        { status: 500, headers: CORS_HEADERS },
      );
    }

    const url = new URL(request.url);
    if (url.pathname !== "/health" && !url.pathname.startsWith("/api/")) {
      return Response.json(
        { error: "Not found" },
        { status: 404, headers: CORS_HEADERS },
      );
    }

    if (env.GATEWAY_BEARER_TOKEN && url.pathname.startsWith("/api/")) {
      const auth = request.headers.get("Authorization") ?? "";
      if (auth !== `Bearer ${env.GATEWAY_BEARER_TOKEN}`) {
        return Response.json(
          { error: "Unauthorized" },
          { status: 401, headers: CORS_HEADERS },
        );
      }
    }

    const upstreamUrl = new URL(url.pathname + url.search, env.BACKEND_ORIGIN);
    const upstreamReq = new Request(upstreamUrl.toString(), {
      method: request.method,
      headers: request.headers,
      body: request.method === "GET" || request.method === "HEAD" ? undefined : request.body,
    });

    const resp = await fetch(upstreamReq);
    const headers = new Headers(resp.headers);
    Object.entries(CORS_HEADERS).forEach(([k, v]) => headers.set(k, v));
    return new Response(resp.body, {
      status: resp.status,
      statusText: resp.statusText,
      headers,
    });
  },
};

