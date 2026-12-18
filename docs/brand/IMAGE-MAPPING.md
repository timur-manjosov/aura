# Aura Bildmaterial: Zuordnung

Alle Bilder: Gold-Verlauf (#F5C542 bis #8A6414) auf Fast-Schwarz (#0A0A0A), ohne Text im Bild. Texte gehören als HTML darüber.

Bedeutung der Formen (konsistent in allen Bildern): offener Ring = Aura/Logo, goldenes Quadrat = aktueller Fakt, Umriss oder gestrichelt = veraltet oder offene Frage, dünne Linien = Verknüpfungen.

| Nr. | Datei | Maße | Größe | Verwendung | Hinweis |
|---|---|---|---|---|---|
| Profil | `brand/aura-logo-1024.png` | 1024×1024 | 688 KB | Discord-Profilbild, Logo, Basis für Favicon |  |
| 1 | `discord/banner-network-1360x480.png` | 1360×480 | 587 KB | Discord-Banner des Bots (gewählt) | Links bewusst ruhig, dort sitzt das Profilbild |
| 2 | `discord/banner-alt-cipher-1360x480.png` | 1360×480 | 845 KB | Alternatives Discord-Banner |  |
| 3 | `discord/banner-alt-city-1360x480.png` | 1360×480 | 807 KB | Alternatives Discord-Banner |  |
| 4 | `social/og-link-preview-1200x630.png` | 1200×630 | 590 KB | Open-Graph-Bild für Linkvorschau (Discord, Social) | Linke Hälfte frei für Titel; Titel per HTML/Meta, nicht ins Bild brennen |
| 5 | `hero/hero-flat.webp` | 1920×1080 | 63 KB | Website-Hero (Startseite) | Linke ~45 % frei für Überschrift |
| 6 | `hero/hero-3d.webp` | 1920×1080 | 45 KB | Launch-Ankündigung, Pricing-Hero, sparsam einsetzen | Unterer Hintergrund hat leichten Grauverlauf, auf Seite weich ausblenden |
| 2 | `sections/divider-cipher.webp` | 1920×525 | 195 KB | Trenner zwischen Website-Sektionen | Breite Bandform ohne schwarze Balken |
| 3 | `sections/city-night.webp` | 1920×584 | 84 KB | Große Sektion, z. B. „Aura kennt den Server“ | Breite Bandform ohne schwarze Balken, sehr dunkel |
| 20 | `sections/background-texture.webp` | 1920×1080 | 42 KB | Seitenhintergrund, mit niedriger Deckkraft unter Text |  |
| 7 | `features/ask.webp` | 1600×1200 | 36 KB | Funktion: Frage beantworten (/aura-ask) |  |
| 8 | `features/proactive.webp` | 1600×1200 | 24 KB | Funktion: Proaktive Hilfe | Ring hat hier eine seitliche Lücke, leicht anders als das Logo |
| 9 | `features/onboarding.webp` | 1600×1200 | 38 KB | Funktion: Onboarding |  |
| 10 | `features/digest.webp` | 1600×1200 | 43 KB | Funktion: Digest |  |
| 11 | `features/supersession.webp` | 1920×1080 | 21 KB | Funktion: Was früher galt (Ablösung alter Fakten) |  |
| 12 | `features/sources.webp` | 1600×1200 | 17 KB | Funktion: Quellenangaben |  |
| 13 | `features/linked-facts.webp` | 1600×1200 | 83 KB | Funktion: Verknüpfte Fakten |  |
| 14 | `features/review.webp` | 1600×1200 | 16 KB | Dashboard „Prüfen“ (Vorschläge freigeben) |  |
| 15 | `features/backfill.webp` | 1600×1200 | 27 KB | Funktion: Verlauf einlesen (Backfill) |  |
| 16 | `trust/privacy.webp` | 1600×1200 | 25 KB | Datenschutz-Bereich |  |
| 17 | `trust/languages.webp` | 1600×1200 | 42 KB | Bereich „Neun Sprachen“ |  |
| 18 | `trust/self-hosting.webp` | 1600×1200 | 32 KB | Bereich Selbst hosten / Infrastruktur | Ring ist dünner als im Logo |
| 19 | `pricing/tiers.webp` | 1920×1080 | 42 KB | Preisseite (drei Tarife) |  |
| 21 | `states/empty-no-facts.webp` | 1600×1200 | 37 KB | Dashboard: leerer Zustand („noch keine Fakten“) |  |
| 22 | `states/not-found-404.webp` | 1920×1080 | 27 KB | 404-Seite |  |

`manifest.json` enthält dieselbe Liste maschinenlesbar, dazu englische Alt-Texte (`alt_en`), die pro Sprache übersetzt werden können.

## Verwendung auf der Website (Stand Stufe 4b, 2026-12-17)

Jedes Bild unter `web/frontend/public/images` ist eingebaut; die vollständige Liste steht in `docs/DESIGN.md`, Abschnitt "Images". Entscheidungen dieser Runde:

| Datei | Wo | Begründung |
|---|---|---|
| `hero/hero-3d.webp` | Hero der Startseite auf breiten Bildschirmen (ab 56rem), rechts hinter dem freien Textbereich | Der gebürstete 3D-Ring wirkt groß als ruhiges, physisches "Tresor"-Objekt; sein grauer Boden wird nach unten in den Seitenhintergrund ausgeblendet (Hinweis Nr. 6). |
| `hero/hero-flat.webp` | Hero der Startseite auf schmalen Bildschirmen, unter dem Text | Klein wirkt die flache Version mit klarem Ring und Bahnen besser als die feine 3D-Schattierung. Beide stehen im selben `<picture>`, es lädt immer nur eines; nie beide zugleich. |
| `trust/self-hosting.webp` | Lizenzblock am Ende des Abschnitts "Kontrolle und Datenschutz" | Illustriert den wahren Satz "Quellcode öffentlich unter AGPL-3.0-only, selbst betreibbar"; keine Zusage zu Preis, Hilfe oder Funktionsumfang. |

Keine Bilddatei wurde erzeugt, geändert oder umbenannt.

## Stufe 6d (2026-12-18)

Kein neues Bild und keine neue Bilddatei. Die neuen Web-Elemente (Beispielkarte auf der Startseite, Verlaufskette, Fortschrittslinie im Prüfeingang) sind reines CSS in der Formensprache: offener Ring, gefülltes und gestricheltes Quadrat, dünne Linien. Die Zuordnung oben bleibt unverändert.

## Stufe 6e (2026-12-18)

Kein neues Bild und keine neue Bilddatei; jedes Bild bleibt eingebaut. Geändert hat sich nur, wo und wie einige stehen:

| Datei | Wo jetzt | Begründung |
|---|---|---|
| `hero/hero-3d.webp`, `hero/hero-flat.webp` | Hero, mit elliptischer Maske statt rechteckigem Ausschnitt | Die Bildkante war als Rechteck sichtbar; die Maske lässt den Ring in den Seitenhintergrund übergehen. |
| `features/supersession.webp` | Gedämpfter Hintergrund der "Bühne" im Abschnitt "Was sich ändert", unter der animierten Kette | Bild und Kette zeigen dieselbe Ablösung; das Bild gibt der Kette Tiefe, ohne Text zu tragen. |
| `sections/city-night.webp` | Band unter dem Problem-Abschnitt | Unverändert in der Rolle, neu nach dem Scroll-Bild des Problems platziert. |
| `pricing/tiers.webp` | Neben der Fußnote unter den drei Tarifen | Drei Tarife, drei Formen; keine Zahl und kein Preis im Bild. |
| `sections/background-texture.webp` | Hero und neuer Schlussabschnitt | Ruhige Textur hinter dem Ring des Schlussaufrufs. |

Die neue Szene "Aus Nachricht wird Fakt" (DistillScene), die Ringe der Server-Übersicht und die Zählzeichen der Übersichten sind reines CSS in der Formensprache.

## Nicht enthalten (ersetzt)

- Nr. 9 erster Versuch: Quadrat wirkte, als flöge es hinaus; ersetzt
- Nr. 6 / 8 / 11 / 13 / 14 alte Versionen: durch korrigierte Versionen ersetzt
