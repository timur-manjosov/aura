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
| Interaction | `--tap-target` 44px, `--focus-ring`, `--duration-fast/base/slow/reveal`, `--ease-out`, `--stagger-step` |
| Depth | `--shadow-card` (one soft shadow, never a glow), `--gradient-hairline` (the hover line) |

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
| `Section` | `components/ui` | A landing section: numbered eyebrow (`index`), `h2`, subtitle; `aria-labelledby` names the region |
| `Button`, `LinkButton` | `components/ui` | Primary (gold) and secondary (outlined); as `<button>` or link; `plain` for backend routes such as the login |
| `Card` | `components/ui` | Raised surface with a fine gold border; a gold hairline on hover and focus; `revealOrder` joins a scroll reveal |
| `LoadingLine` | `components/ui` | A dashed square and "Loading…", announced politely |
| `Badge` | `components/ui` | Small label; `gold` for Pro |
| `StatusMark` | `components/ui` | Current / outdated / open |
| `CodeChip` | `components/ui` | A slash command in mono, never translated |
| `EmptyState` | `components/ui` | Illustration, title and text for an empty list |
| `Notice` | `components/ui` | Success / warning / error / info message; `live` announces it |
| `PageShell`, `SiteHeader`, `SiteFooter` | `components/site` | Skip link, banner, main, contentinfo |
| `BrandPicture` | `components/site` | An image from the registry with its size and translated alt text |
| Landing sections | `components/landing` | One component per section |
| `AccountMenu`, `GuildCard`, `GuildGrid`, `GuildGridSkeleton` | `components/dashboard` | The server cards of the dashboard and of `/setup`, their grid and their loading state |
| `KnowledgeChain` | `components/landing` | The hero's animated knowledge-chain scene |
| `CipherStrip` | `components/brand` | The footer's static ornament of fact shapes |
| `useScrollReveal`, `revealProps`, `enterStyle` | `components/motion` | Scroll reveal and staggered entrances |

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
| `hero/hero-3d` | Hero background on wide screens (from 56rem), right of the heading |
| `hero/hero-flat` | Hero image on narrow screens, under the text |
| `sections/background-texture` | Behind the hero and the closing section, low opacity, decorative |
| `sections/city-night` | Band after the problem section |
| `sections/divider-cipher` | Decorative band before the privacy section |
| `features/ask`, `proactive`, `onboarding`, `digest` | The four moments |
| `features/supersession`, `sources`, `linked-facts`, `backfill` | The change section |
| `features/review`, `trust/privacy`, `trust/languages` | The control and privacy section |
| `trust/self-hosting` | The licence block that closes the privacy section |
| `pricing/tiers` | Pricing |
| `states/empty-no-facts` | `EmptyState`, e.g. no manageable servers |
| `states/not-found-404` | The 404 page |
| `social/og-link-preview-1200x630.png` | Open Graph and Twitter card |
| `brand/aura-logo-1024.png` | Source of `app/icon.png` and `app/apple-icon.png` only |

Every image in `public/images` is used. The two hero images share one
`<picture>` (art direction), so a browser loads exactly one; it loads eagerly
with high priority as the page's largest element, and every other image is
lazy. The 404 image is preloaded on its own page. Brand images are served
with a one-day `Cache-Control` and revalidation (`next.config.mjs`).

## Motion

Motion is decoration. It explains or acknowledges, it never carries content,
and it never slows anything down.

Rules, each held by `web/backend/tests/test_frontend_motion.py`:

- Only `opacity` and `transform` are animated or transitioned. Colour, border
  and filter changes on hover are instant.
- Every animation and transition is declared inside
  `@media (prefers-reduced-motion: no-preference)`. With `reduce`, a global
  rule in `globals.css` additionally sets `animation: none` and
  `transition: none` on everything and turns off smooth scrolling; each
  element then shows its final, static state.
- A CSS module renames its keyframes, so every animation names keyframes
  defined in its own file; the shared `fade-in-up` is used only through the
  global `.enter` class. (The hero's entrance had silently referenced a
  renamed name and never played; fixed in Stufe 4b.)
- Decorative SVGs are `aria-hidden`. Nothing blinks or flickers; the loading
  placeholders breathe slowly between 55 % and 100 % opacity.
- Boxes are reserved (`aspect-ratio`, image sizes), so nothing shifts when
  motion or images arrive.

What moves:

| Where | What | How long |
|---|---|---|
| Hero | The knowledge-chain scene (below) | 10 s loop, paused off screen |
| Landing sections | Header, cards and blocks fade in and rise 12 px, once, staggered by 70 ms (capped at 6 steps) | 640 ms |
| Cards | A gold hairline draws along the top edge on hover and keyboard focus | 220 ms |
| Buttons | Rise by 1 px on hover and focus | 120 ms |
| 404, error, `/setup`, dashboard | Content enters once, staggered (`.enter`) | 640 ms |
| Loading | Placeholder cards and the dashed square breathe | 1.8 s, alternating |

**Scroll reveal** (`useScrollReveal`): an element opts in with
`data-reveal=""`. After mount, only elements still below the fold are marked
`hidden` and revealed the first time they intersect the viewport, so nothing
visible blinks out. Without JavaScript, without IntersectionObserver or with
reduced motion, nothing is ever hidden.

### The knowledge-chain scene

`components/landing/KnowledgeChain.tsx` draws the knowledge model in the shape
language: three current facts (solid squares) joined by thin lines lead into
the ring. A new fact appears above the middle one; the middle one becomes
superseded (its fill fades, the dashed outline stays, its solid link fades to
a dashed trace), the link to its successor draws upward, and the chain
continues through the new fact. The scene rests, fades back and repeats.

- One cycle is 10 seconds (a test caps it at 12): 12 % rest, the new fact
  arrives, the replacement, the new link, then a long rest on the end state.
- The base styles are the end state; the animation runs from the start state
  towards it. With reduced motion the finished picture is what shows.
- An IntersectionObserver sets `data-playing="false"` while the scene is off
  screen, which pauses every animation in it.
- The caption under the scene says in words what it shows; the SVG itself is
  hidden from assistive technology.

Limits: it is small on purpose (about 30 rem wide, six animated elements) and
does not respond to input. Browsers paint SVG animations on the main thread;
at this size that is cheap, but a larger or busier scene should be measured
first.

### The cipher note

Monospace is used for small labels: section numbers (`01`–`05`), status
labels, counts (with tabular figures), commands. The footer's `CipherStrip` is
the one cipher-like ornament: a fixed row of the three fact shapes. It is built
from brand shapes, never from digits or hex, so it cannot be read as a hash,
key or fingerprint, and it claims nothing about cryptography. The only
security statements on the site are those `docs/FEATURES.md` backs:
encryption at rest with SQLCipher (optional, the operator's), deletion, logs
without content.

## Accessibility

- One `h1` per view, no skipped heading levels, landmarks for banner, main
  and contentinfo, and a skip link that moves focus to `main`.
- A visible gold focus ring on every focusable element.
- Every control is at least 44 × 44 px.
- `prefers-reduced-motion` turns off every transition and animation (see
  "Motion").
- Server and user names are cleaned of control and format characters
  (`lib/displayText.ts`) and isolated in `<bdi>`, so right-to-left names
  cannot reorder the text around them. No Discord ID is ever shown.
- The layout works from 360 px to 1920 px; the header's navigation moves to
  its own horizontally scrolling row on narrow screens.

## Internationalisation

Every visible text, alt texts included, is a key in the nine catalogues in
`lib/locales/`. The locale is resolved in the browser from
`navigator.language` (`components/i18n/LocaleProvider.tsx`), which also sets
the document's `lang`. Server-rendered HTML and metadata are en-US.

## Stufe 6d

One handwriting for the web and for Discord: **calm, exact, quietly alive.**
Aura's promise is that it knows what is true *now* and what used to be. So
the design spends its attention on exactly that -- a statement, where it comes
from, whether it still holds -- and on what the reader can do next. Nothing
else gets a colour, a motion or a symbol.

### Guiding ideas

1. **The statement first, the proof one glance below, the next step one tap
   away.** Every surface is ordered the same way: what this is, the one thing
   to know, where it comes from, what to do now.
2. **Shape before colour, words before shape.** The brand's shapes (open ring
   = Aura, solid square = current, outlined square = superseded or open, thin
   line = link) mark state everywhere; a word always says the same thing, so
   colour and shape are never the only carrier of a meaning.
3. **No dead ends.** An empty state names the step that fills it; an error
   names the cause and the fix ("Aura needs *Send Messages* in #news. Give it
   that permission in the channel settings, then try again.").
4. **Motion explains a change of state, once.** A fact becoming superseded,
   a decision being saved, a page arriving. It never loops for attention
   outside the hero scene, and `prefers-reduced-motion` shows the end state.

### Values (web)

| Token | Value | Why |
|---|---|---|
| Space | 4 px grid (`--space-1` ... `--space-24`) | unchanged; rhythm comes from fewer, larger steps |
| Type | Geist Sans / Mono; display 40-64 px fluid, body 16-17 px, labels 12-13 px mono uppercase | one display size per page, mono only for labels, counts and commands |
| Radius | 6 / 10 / 16 px | small for chips, medium for controls, large for cards |
| Depth | one soft shadow, gold hairlines; no glow | depth by line and tone, never by light |
| Motion | 120 ms (feedback), 220 ms (state), 640 ms (entrance); `cubic-bezier(0.22, 1, 0.36, 1)` | fast to answer, slow only to arrive |
| What moves | `opacity` and `transform` only | compositor-only, no layout shift |

### The web in Stufe 6d

- **An example you can try** (`AskDemo`, under the four moments on the landing
  page): three questions, one answer card each, drawn in the Discord card's
  grammar (ring, numbered sources, a replaced fact dashed and struck through,
  "Not recorded: ..." in words, "AI-generated" at the foot). It says twice that
  it is an example on an invented server; every sentence is a translation key
  and every date a fixed day. All cards share one grid cell, so choosing a
  question never moves the page; nothing plays by itself.
- **The history as a chain** (`FactDetail`): every step says "Version 2 of 3"
  and "Replaced #9 on ...", is tied to one thin rail by a short tick, a
  replaced fact dashed, the opened one gold.
- **The review inbox by keyboard** (`ReviewView`): with focus in the
  candidate, C confirms (a contradiction still asks its second step), D
  discards, S skips (only this page's order, nothing is sent), Escape leaves
  the second step. Focus moves to the next candidate's heading after each
  decision. A thin gold line shows what was decided in this visit; the
  hint is left out on touch screens.
- **Tools**: no new package (docs/WEB-DEPENDENCIES.md). CSS modules and
  React state were enough; a motion library would have added a runtime
  dependency and JavaScript for two fades and one line that grows. Budget:
  the build's gzipped JavaScript grows by at most 12 kB, about half of it the
  new sentences in nine languages (measured: 333.1 kB to 344.3 kB).

### The grammar of a Discord message

Every message Aura sends in the Stufe 6d looks is built from the same five
parts, always in this order; a part that has nothing to say is left out.

| Part | Where (embed / container) | Holds |
|---|---|---|
| Context line | author line / subtext | the kind's symbol and what this is about (the question, "Digest", "Welcome to ...") |
| Statement | description / text | the lead in plain words; details as bullets |
| Quiet notes | italics / subtext | what is not recorded, a conflict, a limit |
| Proof | sources field / subtext after a divider | `` `1` #channel · date ``, each a link built from IDs |
| Footer and actions | footer / subtext, then a row of buttons | one calm line (what Aura is, privacy); link buttons to the sources |

Symbols are monochrome text characters only, never colour emoji (the list and
its check: `lyvure.glyphs`): `◯` answer, `◎` proactive answer, `□` possibly
related, `◔` limit, `✕` refused, `≡` digest, `→` welcome, `◆` plan, `✓` done;
`■` / `□` mark a current / superseded fact. The embed strip is a bronze-gold
for Aura's own voice, grey for replies no model wrote, a muted red for an
error -- each at least 3:1 against every Discord theme.

Every member-written piece of text passes through `lyvure.display_safety`
exactly once before it is shown: no markup, no mention, no clickable link can
come out of a fact, a channel name or a server name.

### What this stage deliberately does not do

- No light theme, no new colour, no new illustration style, no text in images.
- No celebration (no confetti, no "Great job!"), no counters that are not real
  data, no animation that loops for attention.
- No new capability: buttons and menus only open what a command already does,
  and every click is checked again exactly as the command checks it.
- No change to what Aura says: prompts, contract, checks and thresholds are
  untouched; the new looks only change how the same words are arranged.

## Stufe 6e, Web

The whole web, redrawn in one handwriting: **a quiet vault with one warm
light.** Near-black depth, glass where something floats over the page, gold
only where the eye should land, and motion that shows a fact changing state.
It is the same brand (ring, squares, thin lines, the gold gradient, mono
labels); only the depth, the light and the rhythm are new.

### Guiding ideas

1. **Depth by layer, not by border.** Page, panel, card and control are four
   tones (`--color-bg`, `--color-surface`, `--color-surface-raised`,
   `--color-surface-high`), each with a faint top light (`--surface-light`)
   and a neutral hairline (`--color-line-hair`). Gold edges are kept for the
   one surface of a group that should be seen first (`Card tone="highlight"`).
2. **One light, never a glow.** The page has one fixed, static ambient light
   at the top and a cipher grid that fades out (`body::before/::after`).
   Nothing pulses and nothing is lit from behind in colour.
3. **The product explains itself in motion.** The landing page shows the
   record working: messages become a fact, a fact is replaced and stays in the
   history, facts link. Each scene plays only on screen, pauses off screen,
   and its base styles are the end state.
4. **Every action answers.** A button that is busy shows Aura's turning ring
   and `aria-busy`; a notice that answers something settles in once and is
   announced; loading draws the shape of what is coming (`Skeleton`).
5. **The signed-in pages are an app.** The header switches to the app's links
   (`PageShell mode="app"`); every area of a server shares one frame: the way
   back, the area's glyph and name, the heading, and a sticky glass row of the
   five areas.

### Values

| Token | Value | Why |
|---|---|---|
| Display | `--text-display` 42-84 px fluid, `--tracking-display` -0.035em, `--gradient-display` warm white into gold | one display size, on the landing page only |
| Radius | 6 / 10 / 16 / 22 px (`sm` / `md` / `lg` / `xl`) | chips, controls, cards, panels |
| Depth | `--shadow-card`, `--shadow-float`; `--surface-light` | low, soft shadows; light from above |
| Edge | `--gradient-edge` (a gradient border) | the highlighted card of a group |
| Motion | 120 / 220 / 480 / 720 ms; `--ease-out` `cubic-bezier(0.22, 1, 0.36, 1)`, `--ease-in-out` | fast to answer, slow only to arrive |

### Motion language

| What moves | When | How long | Why |
|---|---|---|---|
| Sections and cards rise 12 px and fade in | first time on screen | 720 ms, staggered 70 ms, capped | orientation: the page arrives in reading order |
| The header's glass | after the first scrolled pixel | 220 ms opacity | separates the header only when content is under it |
| The current area's tab | on arrival | 480 ms scale 0.96 to 1 | says where you are |
| Notices | when they answer something | 480 ms, 4 px | feedback, once |
| Busy buttons, loading marks | while waiting | ring turns 0.9 s, mark breathes 1.8 s | the wait is visible, never a blink |
| Landing scenes | only while visible | cycles of at most 12 s | explain supersession and linking |

Only `opacity` and `transform` move. Every rule sits in a
`prefers-reduced-motion: no-preference` query and the global backstop turns
everything off; the static end state is designed, not left over.

### What this stage deliberately does not do

- No new package, no animation or component library, no icon font: CSS and a
  few small hooks do it (see `docs/WEB-DEPENDENCIES.md`).
- No light theme, no new colour, no illustration style, no text in images.
- No pointer-following light, no parallax driven by script, no autoplaying
  loop outside a landing scene.
- No change to what is sent or allowed: every page asks only backend routes
  that existed before. The one new request is the knowledge area reading the
  server's data overview (`GET .../data`, the same route the data area uses)
  for its summary; when that fails, the summary is left out.

### The pages

| Page | What is new |
|---|---|
| Landing | A story in seven acts (problem, how it works, moments, what changes, control, plans, way in); the record card in the hero; the scene "a message becomes a fact"; the supersession chain on a stage; three plans (Free, Pro, Pro Plus) without amounts |
| Sign-in and errors | A sign-in panel that says what Aura reads (identity and server list, never a password) and what an expired session means; 404 and the error page with the ring, a mono code and two ways on |
| Overviews (`/`, `/setup`) | A summary row computed from the list already loaded (servers, with Pro features, on Free, billing to check); area links on each card; a filter from 9 servers and pages of 24, so 200+ servers stay usable |
| Server areas | One frame (way back, glyph, heading, sticky glass tabs); setup with "What applies now" beside the form and a sticky bar to the review step on phones; knowledge as a ledger with segmented filters and counts; skeletons for loading; busy buttons for every decision; the plan's monthly usage as a meter |

All examples (hero record, scene, `/lyvure-ask` card) carry a visible
"Example, invented" label; the scenes themselves are `aria-hidden` and
described by a caption.
