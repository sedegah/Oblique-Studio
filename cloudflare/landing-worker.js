const SECURITY_HEADERS = {
  "Content-Security-Policy": [
    "default-src 'none'",
    "script-src 'self'",
    "style-src 'self'",
    "img-src 'self'",
    "font-src 'self'",
    "manifest-src 'self'",
    "connect-src 'self'",
    "base-uri 'none'",
    "form-action 'none'",
    "frame-ancestors 'none'",
    "object-src 'none'",
    "upgrade-insecure-requests",
  ].join("; "),
  "Strict-Transport-Security": "max-age=63072000; includeSubDomains; preload",
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Referrer-Policy": "strict-origin-when-cross-origin",
  "Permissions-Policy": [
    "accelerometer=()",
    "autoplay=()",
    "camera=()",
    "display-capture=()",
    "encrypted-media=()",
    "fullscreen=()",
    "geolocation=()",
    "gyroscope=()",
    "magnetometer=()",
    "microphone=()",
    "midi=()",
    "payment=()",
    "picture-in-picture=()",
    "publickey-credentials-get=()",
    "screen-wake-lock=()",
    "usb=()",
  ].join(", "),
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
  "Cross-Origin-Resource-Policy": "same-origin",
  "X-Permitted-Cross-Domain-Policies": "none",
  "X-XSS-Protection": "0",
};

function secure(response) {
  const headers = new Headers(response.headers);
  for (const [name, value] of Object.entries(SECURITY_HEADERS)) {
    headers.set(name, value);
  }
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

// Versioned installer downloads. R2 objects are served directly from this
// Worker so visitors never receive a redirect to a temporary signed URL.
// The v1.0.0 entry can also be streamed from the official GitHub release.
const DOWNLOAD_ROUTES = {
  "/downloads/ObliqueSetup-v1.0.0.exe": {
    key: "ObliqueSetup-v1.0.0.exe",
    upstream: "https://github.com/sedegah/Oblique/releases/download/v1.0.0/ObliqueSetup.exe",
  },
  "/downloads/ObliqueSetup-v1.1.0.exe": {
    key: "ObliqueSetup-v1.1.0.exe",
  },
};

function installerHeaders() {
  return {
    "Content-Type": "application/vnd.microsoft.portable-executable",
    "Content-Disposition": 'attachment; filename="ObliqueSetup.exe"',
    "Cache-Control": "public, max-age=31536000, immutable",
  };
}

async function downloadFromR2(request, env, route) {
  if (!env.DOWNLOADS) return null;
  const headers = new Headers(installerHeaders());
  if (request.method === "HEAD") {
    const object = await env.DOWNLOADS.head(route.key);
    if (!object) return null;
    headers.set("Content-Length", String(object.size));
    headers.set("ETag", object.httpEtag);
    return new Response(null, { status: 200, headers });
  }
  const object = await env.DOWNLOADS.get(route.key);
  if (!object) return null;
  headers.set("Content-Length", String(object.size));
  headers.set("ETag", object.httpEtag);
  return new Response(object.body, { status: 200, headers });
}

async function downloadFromUpstream(request, upstream) {
  let response;
  try {
    response = await fetch(upstream, {
      method: request.method,
      redirect: "follow",
      headers: { "User-Agent": "Oblique-Installer/1.0" },
    });
  } catch {
    return new Response("The installer is temporarily unavailable. Please try again shortly.", {
      status: 502,
      headers: { "Content-Type": "text/plain; charset=utf-8" },
    });
  }
  if (!response.ok) {
    return new Response("The installer is temporarily unavailable. Please try again shortly.", {
      status: 502,
      headers: { "Content-Type": "text/plain; charset=utf-8" },
    });
  }
  const headers = new Headers(installerHeaders());
  headers.set("Cache-Control", "public, max-age=3600");
  const length = response.headers.get("Content-Length");
  if (length) headers.set("Content-Length", length);
  return new Response(request.method === "HEAD" ? null : response.body, { status: 200, headers });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    // Redirect plain HTTP to HTTPS at the edge before serving anything.
    if (url.protocol === "http:") {
      url.protocol = "https:";
      return secure(Response.redirect(url.toString(), 308));
    }

    if (request.method !== "GET" && request.method !== "HEAD") {
      return secure(
        new Response("Method Not Allowed", {
          status: 405,
          headers: {
            Allow: "GET, HEAD",
            "Content-Type": "text/plain; charset=utf-8",
          },
        })
      );
    }

    const download = DOWNLOAD_ROUTES[url.pathname];
    if (download) {
      let response = await downloadFromR2(request, env, download);
      if (!response && download.upstream) {
        response = await downloadFromUpstream(request, download.upstream);
      }
      if (response) return secure(response);
      return secure(
        new Response("This installer is being published. Please try again shortly.", {
          status: 503,
          headers: {
            "Content-Type": "text/plain; charset=utf-8",
            "Cache-Control": "no-store",
          },
        })
      );
    }

    return secure(await env.ASSETS.fetch(request));
  },
};
