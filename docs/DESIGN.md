# Design system of the web frontend

The landing page and the dashboard (`web/frontend`) share one small design
system: CSS custom properties in `app/globals.css`, CSS Modules per
component, and a few presentational React components. There is no UI library
and no CSS framework.

## Direction

Fintech minimalism with a slight cypherpunk note: near-black surfaces, fine
gold lines, a mono font for labels and commands. No neon, no glow, no emoji.
The gold gradient is reserved for the logo, the primary button, important lines
and heading accents, and is never used as a flat fill for text blocks.

## Tokens (`app/globals.css`)

| Group | Tokens |
|---|---|
| Colour | `--color-bg` #0A0A0A, `--color-surface` #111111, `--color-surface-raised` #161616, `--color-text` #EDEDED, `--color-text-muted` #A1A1A1, `--color-text-subtle` #8F8F8F, `--color-text-on-gold` #0A0A0A |
| Gold | `--color-gold-300` #F5C542, `--color-gold-500` #B8860B, `--color-gold-700` #8A6414; `--gradient-gold` (three stops, logo and heading accents), `--gradient-gold-button` (#F5C542 → #B8860B only) |
| Lines | `--color-line` and `--color-line-strong` (gold at 14 % and 32 % opacity), `--color-line-neutral` |
| State | `--color-danger` #FF8A80, `--color-warning` #F4C77A, `--color-success` #9FD8A8 |
| Type | `--font-sans` (Geist Sans), `--font-mono` (Geist Mono); `--text-xs` … `--text-4xl` (the larger steps fluid with `clamp`); `--leading-*`, `--tracking-*` |
| Space | `--space-1` … `--space-24` on a 4 px grid |
| Shape | `--radius-sm/md/lg/full`, `--container-max` 72rem, `--container-narrow` 48rem, `--container-padding` |
| Interaction | `--tap-target` 44px, `--focus-ring`, `--duration-fast/base/slow`, `--ease-out` |

### Contrast (WCAG 2.1 AA, computed)

| Foreground on background | Ratio | Use |
|---|---|---|
| #EDEDED on #0A0A0A / #161616 | 16.9 / 15.5 | Body text |
| #A1A1A1 on #0A0A0A / #161616 | 7.7 / 7.0 | Muted text |
| #8F8F8F on #111111 / #161616 | 5.8 / 5.6 | Subtle text |
| #F5C542 on #0A0A0A | 12.2 | Gold text, links, labels |
| #0A0A0A on #F5C542 / #B8860B | 12.2 / 6.1 | Text on the primary button (its gradient uses only these two stops) |
| #0A0A0A on #8A6414 | 3.7 | Not used for normal text; large text and decoration only |
| #FF8A80 / #F4C77A / #9FD8A8 on #161616 | 7.9 / 11.5 / 11.1 | Error, warning, success |

The hero heading is gold-gradient text at 40–64 px; every stop clears the 3:1
large-text threshold against the background.

## Fonts

Geist Sans and Geist Mono from the `geist` npm package (SIL Open Font
License), loaded through `next/font/local`: the files are served from
`/_next/static/media` with `font-display: swap`, so no request leaves the site.
One variable file per family covers every weight and every Latin glyph the
nine locales need (checked for German, Spanish, Portuguese, French, Turkish
and Polish letters). Japanese and Korean fall back to the system fonts named
in `--font-sans`. Korean wraps between words (`word-break: keep-all`); headings
and paragraphs hyphenate with the document language and break long words as a
last resort, so German compounds and long Turkish and Polish words never
overflow a column.

## Shape language

| Shape | Meaning | Where |
|---|---|---|
| Open ring | Aura itself | Logo (`components/brand/AuraMark.tsx`) |
| Solid gold square | A current fact | `StatusMark status="current"` |
| Dashed square | An outdated (superseded) fact | `StatusMark status="outdated"` |
| Outlined square | Open: a candidate awaiting review | `StatusMark status="open"` |
| Thin lines | Links between facts, sources | Borders, connectors, illustrations |

`StatusMark` always carries its status in words for assistive technology;
the mark alone never carries meaning.

## Components

| Component | Path | Purpose |
|---|---|---|
| `Container` | `components/ui` | Centred content with the page padding; `narrow` for running text |
| `Section` | `components/ui` | A landing section: eyebrow, `h2`, subtitle; `aria-labelledby` names the region |
| `Button`, `LinkButton` | `components/ui` | Primary (gold) and secondary (outlined); as `<button>` or link; `plain` for backend routes such as the login |
| `Card` | `components/ui` | Raised surface with a fine gold border |
| `Badge` | `components/ui` | Small label; `gold` for Pro |
| `StatusMark` | `components/ui` | Current / outdated / open |
| `CodeChip` | `components/ui` | A slash command in mono, never translated |
| `EmptyState` | `components/ui` | Illustration, title and text for an empty list |
| `Notice` | `components/ui` | Success / warning / error / info message; `live` announces it |
| `PageShell`, `SiteHeader`, `SiteFooter` | `components/site` | Skip link, banner, main, contentinfo |
| `BrandPicture` | `components/site` | An image from the registry with its size and translated alt text |
| Landing sections | `components/landing` | One component per section |
| `AccountMenu`, `GuildCard` | `components/dashboard` | The dashboard's presentational parts |

## Images

Every image the site shows is registered in `lib/images.ts` with its
intrinsic size (copied from `docs/brand/manifest.json`) and the translation
key of its alt text, or `null` for purely decorative images, which get
`alt=""`. Images are served as the files in `public/images` through
`next/image` with `unoptimized: true`: they are pre-compressed WebP, and the
runtime optimiser would add a server-side image pipeline for no visible gain.
Only the hero image is preloaded.

| Image | Where |
|---|---|
| `hero/hero-flat` | Hero background (its free left side carries the heading) |
| `sections/background-texture` | Behind the hero and the closing section, low opacity, decorative |
| `sections/city-night` | Band after the problem section |
| `sections/divider-cipher` | Decorative band before the privacy section |
| `features/ask`, `proactive`, `onboarding`, `digest` | The four moments |
| `features/supersession`, `sources`, `linked-facts`, `backfill` | The change section |
| `features/review`, `trust/privacy`, `trust/languages` | The control and privacy section |
| `pricing/tiers` | Pricing |
| `states/empty-no-facts` | `EmptyState`, e.g. no manageable servers |
| `states/not-found-404` | The 404 page |
| `social/og-link-preview-1200x630.png` | Open Graph and Twitter card |
| `brand/aura-logo-1024.png` | Source of `app/icon.png` and `app/apple-icon.png` only |

Not used: `hero/hero-3d.webp` (only one hero variant is shown) and
`trust/self-hosting.webp` (the repository has no licence yet, so the site
says nothing about self-hosting).

## Accessibility

- One `h1` per view, no skipped heading levels, landmarks for banner, main
  and contentinfo, and a skip link that moves focus to `main`.
- A visible gold focus ring on every focusable element.
- Every control is at least 44 × 44 px.
- `prefers-reduced-motion` turns off every transition and animation.
- The layout works from 360 px to 1920 px; the header's navigation moves to
  its own horizontally scrolling row on narrow screens.

## Internationalisation

Every visible text, alt texts included, is a key in the nine catalogues in
`lib/locales/`. The locale is resolved in the browser from
`navigator.language` (`components/i18n/LocaleProvider.tsx`), which also sets
the document's `lang`. Server-rendered HTML and metadata are en-US.
