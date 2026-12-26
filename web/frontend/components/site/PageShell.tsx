"use client";

import type { ReactNode } from "react";

import { useTranslation } from "@/components/i18n/LocaleProvider";

import { SiteFooter } from "./SiteFooter";
import { SiteHeader, type HeaderMode } from "./SiteHeader";

type PageShellProps = {
  children: ReactNode;
  /** The header's right-hand action; see SiteHeader. */
  headerAction?: ReactNode;
  /** `app` for the signed-in pages: the header links to their areas instead of the landing page's sections. */
  mode?: HeaderMode;
};

/**
 * The landmarks every page shares, in reading order: a skip link, the
 * header (banner), the page's own content (main) and the public site's footer
 * (contentinfo). `main` takes focus from the skip link, so a keyboard user
 * lands on the content rather than on the next header link.
 */
export function PageShell({ children, headerAction, mode = "site" }: PageShellProps) {
  const { translate } = useTranslation();
  return (
    <>
      <a className="skip-link" href="#main">
        {translate("skip_to_content")}
      </a>
      <SiteHeader action={headerAction} mode={mode} />
      <main id="main" tabIndex={-1}>
        {children}
      </main>
      {mode === "site" && <SiteFooter />}
    </>
  );
}
