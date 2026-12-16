"use client";

/**
 * The reader's language, resolved once in the browser and shared by every
 * component below it.
 *
 * The locale comes from `navigator.language` after mount, exactly as the
 * single-page app did before: the server renders en-US, and the client
 * switches once it knows the browser's language. Reading navigator during
 * render would make the first client render disagree with the server HTML.
 * Once resolved, the document's `lang` attribute follows, so screen readers
 * pronounce the text in the right language and CSS hyphenation uses the
 * right dictionary.
 */

import { createContext, useContext, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";

import { DEFAULT_LOCALE, resolveLocale, t } from "@/lib/locales";
import type { Translate } from "@/lib/locales";

type LocaleContextValue = {
  locale: string;
  translate: Translate;
};

const LocaleContext = createContext<LocaleContextValue>({
  locale: DEFAULT_LOCALE,
  translate: (key, params) => t(key, DEFAULT_LOCALE, params),
});

/** Resolve the browser's language and provide `translate` to the tree below. */
export function LocaleProvider({ children }: { children: ReactNode }) {
  const [locale, setLocale] = useState<string>(DEFAULT_LOCALE);

  useEffect(() => {
    const resolved = resolveLocale(typeof navigator === "undefined" ? null : navigator.language);
    setLocale(resolved);
    document.documentElement.lang = resolved;
  }, []);

  const value = useMemo<LocaleContextValue>(
    () => ({ locale, translate: (key, params) => t(key, locale, params) }),
    [locale],
  );
  return <LocaleContext.Provider value={value}>{children}</LocaleContext.Provider>;
}

/** The current locale and its `translate` function. */
export function useTranslation(): LocaleContextValue {
  return useContext(LocaleContext);
}
