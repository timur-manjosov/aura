# Lyvure artwork locations

The [manifest](manifest.json) lists the public web preview and the Discord
upload files. Paths are relative to the roots below.

| Root | File | Dimensions | Purpose |
| --- | --- | --- | --- |
| web/frontend/public/images | social/lyvure-v1-1200x630.png | 1200 × 630 | Static Open Graph and Twitter card |
| web/frontend/app | icon.png | 192 × 192 | Browser icon |
| web/frontend/app | apple-icon.png | 180 × 180 | Apple touch icon |
| assets | discord/lyvure-avatar-1024.png | 1024 × 1024 | Full square profile image, identical to the dark icon export |
| assets | discord/lyvure-cut-1360x480.png | 1360 × 480 | Primary Discord banner on Carbon Black |
| assets | discord/lyvure-porcelain-1360x480.png | 1360 × 480 | Alternative light signature |
| assets | discord/lyvure-layers-1360x480.png | 1360 × 480 | Alternative wordmark with stacked planes on Deep Pine |

## Discord

Run `node scripts/render_discord_brand.mjs` after installing the locked
web dependencies. It uses Next.js’s local copy of Sharp, the approved
[icon export](png/lyvure-dark-1024.png) and the original SVG masters.
It regenerates the four PNGs and the Discord entries in the manifest
without contacting Discord. The lower left stays clear for the avatar.
Only Discord crops the profile image to a circle.

## Web

Render both app icons directly from [icon-dark.svg](lyvure/icon-dark.svg).
The preview uses the dark monogram and wordmark masters on Carbon Black.
Increment its filename version when replacing it and update both the manifest
and the image registry. The web signature embeds both variants in LyvureMark.
The stage and diagram are inline SVG. No photograph, server name or user data
is used in the public preview.
