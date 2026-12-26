# Lyvure design system

Stage 6q.6 uses the same components for the website and dashboard in
`web/frontend`. The [brand guidelines](brand/BRAND.md) define the colours,
clear space and approved [SVG masters](brand/lyvure/). The earlier design
notes below describe the releases in which they appeared.

## Direction

The public page introduces Lyvure with a question, a source check and a
cited answer. The demonstration uses invented messages and has a separate
example for a question without a confirmed source. The features section
shows how a new fact replaces or links to an existing one. The public plan
comparison describes what each plan offers. Only the authenticated plan
page displays prices, using offers returned by the backend.

## Tokens (`app/globals.css`)

Use CSS Modules and semantic custom properties. The page starts in Light
even when the OS is dark. A static script in `ThemeHead` reads only
`lyvure.theme` before first paint. The exact value `dark` selects Dark.
The same HTML attribute controls the palette, colour scheme and signature.
The script and the header switch keep the browser's theme colour in step.
Blocked storage leaves the initial palette light and the switch usable.

| Surface | Normal text | Action and focus |
| --- | --- | --- |
| Porcelain `#F1F7F5` | Carbon Black `#080F10` | Carbon button, Porcelain label, Deep Pine `#193434` focus |
| Carbon Black `#080F10` | Porcelain | Electric Mint `#51EFBA` button, Carbon label, Mint focus |
| Deep Pine `#193434` | Porcelain | Electric Mint |

The demo, privacy section, Pro card and server health panel use the dark
palette in both themes. Carbon on Porcelain has a contrast ratio of 17.83
to 1, Pine on Porcelain 12.24 to 1 and Mint on Carbon 13.26 to 1. Reserve
Mint for dark surfaces. Aim for at least 4.5 to 1 for normal text and 3 to
1 for large text and essential control boundaries.

Use the 8 px grid, half steps for compact controls and 1 px rules. Public
panels and server cards use 18 px corners. Inside a server, controls and
panels use 10–12 px corners. Geist Sans and Geist Mono are bundled through
`geist/font`. Keep the Japanese and Korean system font fallbacks. Use
monospaced text for commands, timestamps and identifiers.

## Components and images

- `PageShell` supplies the skip link, header, main landmark and public
  footer. Theme and site language are available in both headers.
- `LyvureMark` embeds both colours of the monogram and wordmark. Keep the
  full view boxes, the gap in the monogram and the continuous wordmark Y.
  The enclosing link supplies the accessible name. The Docker context
  contains the frontend alone. The asset tests compare the inline path
  data with the master files byte for byte.
- The [image map](brand/IMAGE-MAPPING.md) records the icons and versioned
  1200 × 630 social image. The preview has no server or session data.
- The signed-in home page lists manageable servers with Lyvure and the
  billing actions allowed for the current user. The setup directory also
  includes servers without Lyvure. Cards and list share search, filter and
  pagination state. They use the directory responses without per-row reads.
- The server rail links to the overview, knowledge, review, setup, data
  and plan. A plain guild URL still opens setup. The overview reads counts,
  pending candidates and setup for the selected server. A dash means that
  no count was received. Each failed read has its own message.

## Motion

The demo runs once. It stops while off screen or in a hidden tab. The
question, check, answer and source can all be inspected manually. With
reduced motion the answer is available immediately and all stages remain
selectable. Decorative diagrams stay out of the accessibility tree.
Ordinary transitions use opacity and transforms. Browsers supporting view
transitions can reveal the new theme along a 22.5° cut. Reduced motion
selects the new theme immediately.

## Accessibility and internationalisation

Keep a single page heading, visible keyboard focus and a skip link to the
main landmark. Use text and shape together for status. Keep the review
shortcuts scoped to the current candidate. A contradiction requires a
second explicit confirmation. Preserve focus when opening and closing a
source. Clean user and server names with `lib/displayText.ts` and isolate
directional text. Never use a raw Discord ID as a replacement display name.

The nine catalogues in `lib/locales/` share keys and placeholders. The
server renders English. After mount, `LocaleProvider` updates the language,
document title and visible text together. Choosing another language in the
header applies to the current page and leaves the server's post language
alone.

## Discord · 6q.7

Use the [Discord artwork](brand/IMAGE-MAPPING.md#discord) and the
[client contrast rules](brand/BRAND.md#discord). Classic embeds and
Components V2 share the same palette. Keep Discord text and controls native.
The state stays legible in words even when two colour strips look similar.
A filled cut ▰ introduces an answer, an open cut ▱ a proactive suggestion.
A filled square ■ marks a current fact and an outline □ an open or replaced
one. During review, a contradiction carries a warning, an explanation and
an explicit moderator decision.

Use the localized `fact_add_modal_title` for the Discord message menu,
the modal and the guidance in help, setup, server health and the dashboard.
The English registration is **Add as Lyvure Fact**.

---

The following sections preserve historical decisions for 6d and 6e. Use
the guidance above for current web and Discord work.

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
