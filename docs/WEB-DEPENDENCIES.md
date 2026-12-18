# Web frontend dependencies and their licences

The frontend (`web/frontend`) is AGPL-3.0-only. Every package it ships or
builds with is listed here with a licence compatible with that. Versions are
the ones pinned in `web/frontend/package-lock.json` (Stufe 6e, 2026-12-18).
Stufe 6d added **no** package: the example on the landing page, the history
chain and the review shortcuts are plain React and CSS. Stufe 6e (the web
redesign) added none either: its scenes, glass, skeletons and meters are CSS
transforms and opacity plus one `IntersectionObserver` per scene, which no
animation library would have made smaller or safer.

| Package | Version | Licence | Purpose | Shipped to the browser |
|---|---|---|---|---|
| `next` | 16.5.2 | MIT | framework, routing, build, image handling | yes |
| `react` | 19.3.1 | MIT | components | yes |
| `react-dom` | 19.3.1 | MIT | rendering in the browser | yes |
| `geist` | 1.10.0 | OFL-1.1 | Geist Sans and Geist Mono, self-hosted woff2 (no font CDN) | fonts only |
| `typescript` | 5.9.3 | Apache-2.0 | type checking | no (build only) |
| `@types/react` | 19.3.4 | MIT | types | no |
| `@types/react-dom` | 19.3.0 | MIT | types | no |
| `@types/node` | 22.20.8 | MIT | types | no |

Rules the frontend keeps (checked by tests under `web/backend/tests`):

- No request to another host at runtime: no font, script, image, style,
  analytics or embed from a foreign server; the Content Security Policy in
  `next.config.mjs` allows only the site's own origin.
- A new package needs a reason a few lines of our own code cannot meet, an
  established maintainer, an exact pin in the lockfile, `npm audit` without
  a high finding, and its install scripts read before it is added.
- `npm audit` on 2026-12-18 (after Stufe 6e): 0 vulnerabilities (with and
  without dev dependencies); `package.json` and the lockfile are unchanged
  by Stufe 6e.
