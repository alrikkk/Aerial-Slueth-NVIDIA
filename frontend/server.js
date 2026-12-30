// Copyright 2026 alrikkk
// SPDX-License-Identifier: Apache-2.0

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.join(__dirname, "public");

function loadDotEnv() {
  const candidates = [
    path.join(__dirname, ".env"),
    path.join(__dirname, "..", ".env"),
  ];
  for (const envPath of candidates) {
    if (!fs.existsSync(envPath)) continue;
    const lines = fs.readFileSync(envPath, "utf-8").split(/\r?\n/);
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line || line.startsWith("#")) continue;
      const eq = line.indexOf("=");
      if (eq === -1) continue;
      const key = line.slice(0, eq).trim();
      let value = line.slice(eq + 1).trim();
      if (
        value.length >= 2 &&
        value[0] === value[value.length - 1] &&
        (value[0] === '"' || value[0] === "'")
      ) {
        value = value.slice(1, -1);
      }
      if (key && !(key in process.env)) {
        process.env[key] = value;
      }
    }
    break;
  }
}

loadDotEnv();

const HOST = process.env.HOST || "127.0.0.1";
const PORT = Number(process.env.PORT || 3000);
const API_ORIGIN = process.env.API_ORIGIN || "http://127.0.0.1:8000";
// Kept strictly on the Node.js server side — never sent to browser JS/HTML.
const API_KEY = process.env.LINK_LAB_API_KEY || "";

const STRIP_RESPONSE_HEADERS = new Set([
  "server",
  "x-powered-by",
  "x-api-key",
]);

const MAX_PROXY_BODY_BYTES = 1024 * 1024; // 1 MB
const PROXY_TIMEOUT_MS = 120_000; // 2 min

const SECURITY_HEADERS = {
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Referrer-Policy": "no-referrer",
  "Cross-Origin-Resource-Policy": "same-origin",
  "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
  "Content-Security-Policy":
    "default-src 'self'; " +
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; " +
    "font-src 'self' https://fonts.gstatic.com; " +
    "img-src 'self' data: blob:; " +
    "connect-src 'self'; " +
    "frame-ancestors 'none'; " +
    "base-uri 'none'; " +
    "form-action 'self'",
};

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".otf": "font/otf",
};

function sanitizeHeaders(headers) {
  const clean = { ...SECURITY_HEADERS };
  for (const [key, value] of Object.entries(headers)) {
    if (!STRIP_RESPONSE_HEADERS.has(key.toLowerCase())) {
      clean[key] = value;
    }
  }
  return clean;
}

function sendJsonError(res, status, detail) {
  if (res.headersSent) {
    res.end();
    return;
  }
  res.writeHead(status, {
    ...SECURITY_HEADERS,
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
  });
  res.end(JSON.stringify({ detail }));
}

function proxyToApi(req, res) {
  const rawUrl = req.url || "/";
  if (!rawUrl.startsWith("/") || rawUrl.startsWith("//") || rawUrl.includes("\0")) {
    sendJsonError(res, 400, "Invalid request path.");
    return;
  }

  const targetUrl = new URL(rawUrl, API_ORIGIN);
  const outboundHeaders = {
    ...req.headers,
    host: targetUrl.host,
  };
  // Never forward browser-supplied x-api-key; attach server-side key only.
  delete outboundHeaders["x-api-key"];
  if (API_KEY) {
    outboundHeaders["x-api-key"] = API_KEY;
  }

  const contentLength = Number(req.headers["content-length"] || 0);
  if (Number.isFinite(contentLength) && contentLength > MAX_PROXY_BODY_BYTES) {
    sendJsonError(res, 413, "Request payload exceeds 1 MB limit.");
    req.resume();
    return;
  }

  const proxyReq = http.request(
    targetUrl,
    {
      method: req.method,
      headers: outboundHeaders,
    },
    (proxyRes) => {
      res.writeHead(proxyRes.statusCode || 502, sanitizeHeaders(proxyRes.headers));
      proxyRes.pipe(res, { end: true });
    }
  );

  proxyReq.setTimeout(PROXY_TIMEOUT_MS, () => {
    proxyReq.destroy();
    sendJsonError(res, 504, "Simulation backend timed out.");
  });

  proxyReq.on("error", () => {
    // Do not leak internal backend origin or network details to the browser.
    sendJsonError(res, 502, "Simulation backend is currently unreachable.");
  });

  let bytesRead = 0;
  req.on("data", (chunk) => {
    bytesRead += chunk.length;
    if (bytesRead > MAX_PROXY_BODY_BYTES) {
      proxyReq.destroy();
      sendJsonError(res, 413, "Request payload exceeds 1 MB limit.");
      req.destroy();
      return;
    }
    proxyReq.write(chunk);
  });
  req.on("end", () => {
    if (!proxyReq.destroyed) proxyReq.end();
  });
  req.on("error", () => {
    proxyReq.destroy();
  });
}

function serveStatic(req, res) {
  const rawUrl = req.url || "/";
  if (!rawUrl.startsWith("/") || rawUrl.startsWith("//") || rawUrl.includes("\0")) {
    res.writeHead(400, { ...SECURITY_HEADERS, "Content-Type": "text/plain; charset=utf-8" });
    res.end("Bad Request");
    return;
  }
  let urlPath;
  try {
    urlPath = decodeURIComponent(rawUrl.split("?")[0]);
  } catch {
    res.writeHead(400, { ...SECURITY_HEADERS, "Content-Type": "text/plain; charset=utf-8" });
    res.end("Bad Request");
    return;
  }
  if (urlPath.includes("\0")) {
    res.writeHead(400, { ...SECURITY_HEADERS, "Content-Type": "text/plain; charset=utf-8" });
    res.end("Bad Request");
    return;
  }
  const requested = urlPath === "/" ? "/index.html" : urlPath;
  const resolved = path.resolve(PUBLIC_DIR, "." + requested);

  if (resolved !== PUBLIC_DIR && !resolved.startsWith(PUBLIC_DIR + path.sep)) {
    res.writeHead(403, { ...SECURITY_HEADERS, "Content-Type": "text/plain; charset=utf-8" });
    res.end("Forbidden");
    return;
  }

  fs.readFile(resolved, (err, content) => {
    if (err) {
      res.writeHead(404, { ...SECURITY_HEADERS, "Content-Type": "text/plain; charset=utf-8" });
      res.end("Not Found");
      return;
    }
    const ext = path.extname(resolved).toLowerCase();
    res.writeHead(200, {
      ...SECURITY_HEADERS,
      "Content-Type": MIME_TYPES[ext] || "application/octet-stream",
      "Cache-Control": "no-store",
    });
    res.end(content);
  });
}

const server = http.createServer((req, res) => {
  const urlPath = (req.url || "/").split("?")[0];
  if (urlPath === "/health" || urlPath.startsWith("/api/")) {
    proxyToApi(req, res);
    return;
  }
  serveStatic(req, res);
});

server.listen(PORT, HOST, () => {
  console.log(`Sionna Link Lab dashboard: http://${HOST}:${PORT}`);
  console.log(`API key proxy injection: ${API_KEY ? "enabled" : "disabled (local dev)"}`);
});
