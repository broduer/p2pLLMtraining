/**
 * AlphaAI site Worker.
 *
 * The site is fully static: index.html, styles.css and main.js in ./public.
 * The Worker only serves those assets, so there is no origin logic, no data and
 * no secret to leak. Deploy this directory as a Freebuff Site with
 * assetsDirectory "./public" and entrypoint "worker/index.js".
 *
 * It also stamps every response — assets and the 404 page alike — with the
 * site's security and cache policy, so the headers do not depend on the
 * hosting provider's defaults.
 */

const SECURITY_HEADERS = {
  "content-security-policy":
    "default-src 'self'; " +
    "script-src 'self' https://static.cloudflareinsights.com; " +
    "style-src 'self' 'unsafe-inline'; " +
    "img-src 'self' data:; " +
    "connect-src 'self' https://cloudflareinsights.com https://static.cloudflareinsights.com; " +
    "font-src 'self'; " +
    "frame-ancestors 'none'; " +
    "base-uri 'none'; " +
    "form-action 'none'; " +
    "object-src 'none'",
  "strict-transport-security": "max-age=31536000; includeSubDomains",
  "x-content-type-options": "nosniff",
  "referrer-policy": "strict-origin-when-cross-origin",
  "permissions-policy": "camera=(), microphone=(), geolocation=(), payment=()",
  "x-frame-options": "DENY",
};

const DOCUMENT_CACHE = "public, max-age=0, must-revalidate";
const MEDIA_CACHE = "public, max-age=300, must-revalidate";

/**
 * HTML and code revalidate on every load so a deploy can never leave a page
 * running against the previous stylesheet or script; images keep a short TTL.
 * Documents are detected by content type, not path: Cloudflare serves them at
 * extensionless URLs (`/downloads`, `/docs/protocol`), where a suffix test misses.
 */
const isDocument = (response) =>
  (response.headers.get("content-type") || "").toLowerCase().includes("text/html");
const isCode = (pathname) => pathname.endsWith(".css") || pathname.endsWith(".js");

/**
 * Copy a response (status, body and its existing headers) and layer the site
 * headers on top. The status and body are never touched.
 */
function harden(response, pathname) {
  const hardened = new Response(response.body, response);

  for (const [name, value] of Object.entries(SECURITY_HEADERS)) {
    hardened.headers.set(name, value);
  }
  hardened.headers.set(
    "cache-control",
    response.status === 404
      ? "no-store"
      : isDocument(response) || isCode(pathname)
        ? DOCUMENT_CACHE
        : MEDIA_CACHE,
  );

  return hardened;
}

export default {
  async fetch(request, env) {
    const pathname = new URL(request.url).pathname;
    const response = await env.ASSETS.fetch(request);

    // A graceful 404 for unknown paths instead of a bare fetch error.
    if (response.status === 404) {
      const notFound = new Response(
        "<!doctype html><meta charset=utf-8><title>Not found — AlphaAI</title>" +
          '<meta name=viewport content="width=device-width,initial-scale=1">' +
          "<style>html{color-scheme:dark}body{margin:0;min-height:100vh;display:grid;place-items:center;" +
          "background:#08090b;color:#e9e7e1;font:16px/1.6 system-ui,sans-serif;text-align:center;padding:2rem}" +
          "a{color:#d8ff5f}</style>" +
          "<main><p>This path is not part of the AlphaAI site.</p>" +
          '<p><a href="/">Back to the front page</a></p></main>',
        { status: 404, headers: { "content-type": "text/html; charset=utf-8" } },
      );

      return harden(notFound, pathname);
    }

    return harden(response, pathname);
  },
};
