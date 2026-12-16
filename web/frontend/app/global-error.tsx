"use client";

import { GeistMono } from "geist/font/mono";
import { GeistSans } from "geist/font/sans";

import { LocaleProvider } from "@/components/i18n/LocaleProvider";
import { ErrorView } from "@/components/states/ErrorView";
import { DEFAULT_LOCALE, t } from "@/lib/locales";

import "./globals.css";

/**
 * A failure in the root layout itself. This replaces the whole document, so
 * it brings its own <html>, fonts, styles and language provider, and renders
 * without the site's header and footer in case they are what failed.
 */
export default function GlobalError({ retry }: { error: Error & { digest?: string }; retry: () => void }) {
  return (
    <html lang="en" className={`${GeistSans.variable} ${GeistMono.variable}`}>
      <body>
        <title>{t("error_page_title", DEFAULT_LOCALE)}</title>
        <LocaleProvider>
          <ErrorView onRetry={retry} withShell={false} />
        </LocaleProvider>
      </body>
    </html>
  );
}
