# Lyvure artwork locations

The [manifest](manifest.json) lists the public web preview and the retained
Discord uploads. Paths are relative to the roots below.

| Root | File | Dimensions | Purpose |
| --- | --- | --- | --- |
| web/frontend/public/images | social/lyvure-v1-1200x630.png | 1200 × 630 | Static Open Graph and Twitter card |
| web/frontend/app | icon.png | 192 × 192 | Browser icon |
| web/frontend/app | apple-icon.png | 180 × 180 | Apple touch icon |
| assets | discord/aura-logo-1024.png | 1024 × 1024 | Unchanged Discord profile upload until 6q.7 |
| assets | discord/banner-network-1360x480.png | 1360 × 480 | Current Discord banner |
| assets | discord/banner-alt-cipher-1360x480.png | 1360 × 480 | Alternative Discord banner |
| assets | discord/banner-alt-city-1360x480.png | 1360 × 480 | Alternative Discord banner |

Render both app icons directly from [icon-dark.svg](lyvure/icon-dark.svg).
The preview uses the dark monogram and wordmark masters on Carbon Black.
Increment its filename version when replacing it and update both the manifest
and the image registry. The web signature embeds both variants in LyvureMark.
The stage and diagram are inline SVG. No photograph, server name or user data
is used in the public preview.
