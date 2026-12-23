import { GeistMono } from "geist/font/mono";
import { GeistSans } from "geist/font/sans";
import type { Metadata, Viewport } from "next";

import { LocaleProvider } from "@/components/i18n/LocaleProvider";
import { DEFAULT_LOCALE, t } from "@/lib/locales";

import "./globals.css";

/**
 * Metadata is rendered on the server, before the browser's language is
 * known, so it is always the en-US text -- the same reason `lang` starts as
 * "en" below.
 */
const title = t("meta_title", DEFAULT_LOCALE);
const description = t("meta_description", DEFAULT_LOCALE);

/** The link-preview image; its left half is left free for the title the card shows beside it. */
const SOCIAL_IMAGE = {
  url: "/images/social/og-link-preview-1200x630.png",
  width: 1200,
  height: 630,
  alt: t("image_alt_social", DEFAULT_LOCALE),
};

export const metadata: Metadata = {
  // The documented production origin (DEPLOYMENT.md). Link previews need an
  // absolute image URL, and this is only used to build that URL.
  metadataBase: new URL("https://aura.timurmanjosov.com"),
  // LocaleProvider renders the single document title on both server and client.
  description,
  openGraph: { type: "website", siteName: "Aura", title, description, images: [SOCIAL_IMAGE] },
  twitter: { card: "summary_large_image", title, description, images: [SOCIAL_IMAGE] },
  // The site is not announced yet (CLAUDE.md, "The web stack is public"):
  // the meta tag mirrors the X-Robots-Tag header Caddy already sends, so the
  // page stays out of search indexes even when served without that proxy.
  robots: { index: false, follow: false },
};

export const viewport: Viewport = {
  themeColor: "#0a0a0a",
  colorScheme: "dark",
};

/**
 * The document shell.
 *
 * The two font variables come from the `geist` package through next/font,
 * which self-hosts the files under /_next/static and uses
 * `font-display: swap`: no request leaves the site, and text is readable in
 * the fallback font before the web font arrives.
 *
 * `lang` starts at "en" because the text is rendered in en-US on the server;
 * LocaleProvider switches both the text and `lang` once the browser's
 * language is known.
 */
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${GeistSans.variable} ${GeistMono.variable}`}>
      <body>
        <LocaleProvider>{children}</LocaleProvider>
      </body>
    </html>
  );
}
