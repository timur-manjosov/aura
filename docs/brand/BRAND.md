# Lyvure · Schnitt

Stage 6q.4 · Approved. The cut Y and the **LYVURE** wordmark form the Lyvure identity. The [Discord assets](IMAGE-MAPPING.md#discord) are ready for a separate operator upload.

## Design direction for 6q.6 and 6q.7

For 6q.6, translate the calm precision of Big Tech interfaces into Lyvure’s fintech and cypherpunk aesthetic with generous spacing, clear hierarchy and crisp 1 px rules. For 6q.7, carry that rhythm into illustrations and Discord embeds with sharp cuts, restrained grids and silhouettes that read at chat size.

## Name

Write **Lyvure** in prose, app listings, navigation, sender names and plan labels (Lyvure Pro). Reserve **LYVURE** for the wordmark. Say **Li-wuur**. Use `lyvure.app` as the canonical host, `lyvure.com` for redirects and `support@lyvure.app` for support. Verify routing and mailbox delivery before publication. Keep the name unchanged in all nine locales.

## Colour and contrast

| Colour | Hex | Role |
| --- | --- | --- |
| Carbon Black | `#080F10` | Dark surface, light theme text |
| Deep Pine | `#193434` | Raised dark surface, light theme accent |
| Electric Mint | `#51EFBA` | Detached Y arm, focus and selected controls on dark surfaces |
| Porcelain | `#F1F7F5` | Dark theme text, light surface |

Porcelain on Carbon measures 17.83:1 and on Pine 12.24:1. Mint on Carbon measures 13.26:1 and on Pine 9.11:1. Use Carbon text on Mint. Keep Mint on Porcelain (1.34:1) and Pine on Carbon (1.46:1) decorative only. Meet 4.5:1 for normal text and 3:1 for large text and essential graphics. Pair colour with a label or shape for state.

## Discord

Use the dark square icon and the Carbon Black cut banner by default.
Use only the four master colours for artwork. Discord controls the type,
text colours and native button styles. It accepts a single RGB accent for
both light and dark clients. Each unmixed brand colour falls below 3:1 on
at least one of the six tested Discord backgrounds.

For **embed and container strips only**, `src/lyvure/theme.py` mixes
Electric Mint and Porcelain into Deep Pine in sRGB. The nine solid strips
stay above 3:1 across all six backgrounds. Keep them out of the artwork.
Use the same status in words and a monochrome symbol where applicable.
The cut shapes ▰ and ▱ distinguish answers from proactive suggestions.
A warning triangle △ marks a contradiction during candidate review.

## Master artwork

Use the [SVG masters](lyvure/) at their original aspect ratios with the full viewBox.

- **Monogram.** The cut Y has a stem with a continuous left arm and a detached upper-right wedge. The cut rises to the right at 22.5°. Its two parallel edges leave about 4.5 units of open space on the 64 × 64 grid. Preserve the optical position of both paths.
- **Negative space.** The gap is transparent in the monogram and reveals the square background in the icon. Keep both paths separate even in one ink. Never bridge the gap or simulate it with a stroke, shadow or extra strip of colour.
- **Wordmark.** Use the six outlined letters in one colour. The Y in **LYVURE** is continuous. Preserve the U and R curves and the spacing of all six letters. Never retype or individually reposition them.

| Asset | Files in lyvure/ | Minimum at 1× |
| --- | --- | --- |
| Wordmark | wordmark-dark.svg, wordmark-light.svg | 120 px wide |
| Transparent monogram | monogram-dark.svg, monogram-light.svg | 24 px square |
| App, Discord, favicon | icon-dark.svg, icon-light.svg | 16 px square |
| One ink | wordmark-mono-black.svg, wordmark-mono-white.svg, monogram-mono-black.svg, monogram-mono-white.svg, icon-mono-black.svg, icon-mono-white.svg | Same minimum as the corresponding colour mark |

The website and dashboard start in Light on Porcelain, even on a dark system. Only an explicit saved dark choice switches the initial palette. Use Carbon for primary actions and Pine for focus in Light. The demo, privacy panel, Pro card and server status use dark surfaces in both themes. The square app icons and social preview use Dark. Use Porcelain with an Electric Mint wedge on Carbon or Pine. Light uses Carbon with a Deep Pine wedge on Porcelain. For single-colour use, choose white on dark or black on light. The opaque monochrome icons use the opposite background colour.

Use the complete square icon for Discord, app icons and favicons. Apply circular masks only at display time. The export package contains a 1024 × 1024 PNG for upload and 16, 24 and 32 px PNGs rendered directly from each icon master. Check the open cut in both square and circular views at 100% zoom in all four variants.

Leave at least half the letter height around the wordmark or the combined signature. Leave one quarter of the square width around a standalone monogram. This space is external. Platform avatar slots use their native spacing.

## Type and composition

Use Geist Sans 600–650 for headings (32/36 px, tracking −0.03 em), 500 for controls (14/20 px) and 400 for body (16/24 px). Use Geist Mono 400 for short identifiers (12/18 px). Fall back to system sans, Noto Sans JP or KR and system monospace. Keep native Discord typography.

- Align edges to an 8 px grid. Use 1 px rules, sparse registration ticks and hard diagonal cuts. Keep the area behind the mark quiet.
- Show a full name beside the symbol when the audience is new. Give a standalone image the accessible name Lyvure. Hide decorative repeats from assistive technology.
- Never stretch or rotate the artwork. Keep contours, glows, metallic gradients, organic waves and animated noise out of the mark.
