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

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
};

function sanitizeHeaders(headers) {
  const clean = {};
  for (const [key, value] of Object.entries(headers)) {
    if (!STRIP_RESPONSE_HEADERS.has(key.toLowerCase())) {
      clean[key] = value;
    }
  }
  return clean;
}

function proxyToApi(req, res) {
  const targetUrl = new URL(req.url || "/", API_ORIGIN);
  const outboundHeaders = {
    ...req.headers,
    host: targetUrl.host,
  };
  // Never forward browser-supplied x-api-key; attach server-side key only.
  delete outboundHeaders["x-api-key"];
  if (API_KEY) {
    outboundHeaders["x-api-key"] = API_KEY;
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

  proxyReq.on("error", () => {
    // Do not leak internal backend origin or network details to the browser.
    res.writeHead(502, { "Content-Type": "application/json; charset=utf-8" });
    res.end(
      JSON.stringify({
        detail: "Simulation backend is currently unreachable.",
      })
    );
  });

  req.pipe(proxyReq, { end: true });
}

function serveStatic(req, res) {
  const urlPath = (req.url || "/").split("?")[0];
  const requested = urlPath === "/" ? "/index.html" : urlPath;
  const resolved = path.normalize(path.join(PUBLIC_DIR, requested));

  if (!resolved.startsWith(PUBLIC_DIR)) {
    res.writeHead(403, { "Content-Type": "text/plain; charset=utf-8" });
    res.end("Forbidden");
    return;
  }

  fs.readFile(resolved, (err, content) => {
    if (err) {
      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Not Found");
      return;
    }
    const ext = path.extname(resolved);
    res.writeHead(200, {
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
