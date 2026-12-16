"use client";

import type { ReactNode } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";

import { SiteFooter } from "./SiteFooter";
import { SiteHeader } from "./SiteHeader";

type PageShellProps = {
  children: ReactNode;
  /** Passed to the header; false on the dashboard itself. */
  showDashboardButton?: boolean;
};

/**
 * The landmarks every page shares, in reading order: a skip link, the
 * header (banner), the page's own content (main) and the footer
 * (contentinfo). `main` takes focus from the skip link, so a keyboard user
 * lands on the content rather than on the next header link.
 */
export function PageShell({ children, showDashboardButton = true }: PageShellProps) {
  const { translate } = useTranslation();
  return (
    <>
      <a className="skip-link" href="#main">
        {translate("skip_to_content")}
      </a>
      <SiteHeader showDashboardButton={showDashboardButton} />
      <main id="main" tabIndex={-1}>
        {children}
      </main>
      <SiteFooter />
    </>
  );
}
