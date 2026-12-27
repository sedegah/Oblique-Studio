# Oblique landing page on Cloudflare Workers

Live site: https://oblique.sedegahkimathi.workers.dev

The static landing page lives in `website/`. `cloudflare/landing-worker.js`
serves those assets and adds the HTTPS redirect and security headers.

SEO and discovery files in `website/` include `sitemap.xml`, `robots.txt`,
`site.webmanifest`, the 1200 x 630 Open Graph cover, app icons, and a branded
`404.html`. The home page sets its canonical URL, Open Graph and X card tags,
and structured `SoftwareApplication` microdata.

## Deploy

From the project root, with Wrangler logged in:

```powershell
wrangler deploy -c cloudflare/wrangler.oblique.jsonc --message "Deploy landing page"
```

## Direct installer downloads

Versioned installer links are handled by the same Worker and return HTTP 200
without redirecting the visitor:

- `https://oblique.sedegahkimathi.workers.dev/downloads/ObliqueSetup-v1.0.0.exe`
- `https://oblique.sedegahkimathi.workers.dev/downloads/Oblique_1.1.0.0_x64.msix`

The Worker follows the GitHub release redirect internally and streams the
installer with a download filename. Add another entry to `INSTALLER_ROUTES`
when a new release is published.

## Security

- Plain HTTP is redirected to HTTPS at the edge with a 308 response.
- HSTS, a strict Content Security Policy, frame blocking, MIME sniffing
  protection, referrer and permissions policies, and same-origin isolation
  headers are applied to every response.
- CSP does not use `unsafe-inline`: page styles live in `website/styles.css`.
- Only GET and HEAD requests are served; other methods return 405.
- Missing pages use the branded 404 page with a real 404 status.

## Custom domain

`oblique.studio` is not attached: it is not in this Cloudflare account's zone
list and currently serves a separate old React app. Add the domain to this
Cloudflare account first, then attach it to the `oblique` Worker as a custom
domain.
