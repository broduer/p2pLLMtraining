/**
 * AlphaAI site Worker.
 *
 * The site is fully static: index.html, styles.css and main.js in ./public.
 * The Worker only serves those assets, so there is no origin logic, no data and
 * no secret to leak. Deploy this directory as a Freebuff Site with
 * assetsDirectory "./public" and entrypoint "worker/index.js".
 */
export default {
  async fetch(request, env) {
    const response = await env.ASSETS.fetch(request);

    // A graceful 404 for unknown paths instead of a bare fetch error.
    if (response.status === 404) {
      return new Response(
        "<!doctype html><meta charset=utf-8><title>Not found — AlphaAI</title>" +
          '<meta name=viewport content="width=device-width,initial-scale=1">' +
          "<style>html{color-scheme:dark}body{margin:0;min-height:100vh;display:grid;place-items:center;" +
          "background:#08090b;color:#e9e7e1;font:16px/1.6 system-ui,sans-serif;text-align:center;padding:2rem}" +
          "a{color:#d8ff5f}</style>" +
          "<main><p>This path is not part of the AlphaAI site.</p>" +
          '<p><a href="/">Back to the front page</a></p></main>',
        { status: 404, headers: { "content-type": "text/html; charset=utf-8" } },
      );
    }

    return response;
  },
};
