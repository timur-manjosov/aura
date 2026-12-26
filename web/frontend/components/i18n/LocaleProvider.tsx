"use client";

/**
 * The reader's language, resolved once in the browser and shared by every
 * component below it. An explicit selection lasts for this page session
 * and never changes the guild setting or writes to browser storage.
 *
 * The locale comes from `navigator.language` after mount, exactly as the
 * single-page app did before: the server renders en-US, and the client
 * switches once it knows the browser's language. Reading navigator during
 * render would make the first client render disagree with the server HTML.
 * Once resolved, the document's `lang` attribute follows, so screen readers
 * pronounce the text in the right language and CSS hyphenation uses the
 * right dictionary.
 */

import { createContext, useContext, useEffect, useLayoutEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";

import { DEFAULT_LOCALE, resolveLocale, t } from "@/lib/locales";
import type { Translate } from "@/lib/locales";

type LocaleContextValue = {
  locale: string;
  chooseLocale: (value: string) => void;
  translate: Translate;
};

const LocaleContext = createContext<LocaleContextValue>({
  locale: DEFAULT_LOCALE,
  chooseLocale: () => {},
  translate: (key, params) => t(key, DEFAULT_LOCALE, params),
});

/** Resolve the browser's language and provide `translate` to the tree below. */
export function LocaleProvider({ children }: { children: ReactNode }) {
  const [locale, setLocale] = useState<string>(DEFAULT_LOCALE);

  useEffect(() => {
    const resolved = resolveLocale(typeof navigator === "undefined" ? null : navigator.language);
    setLocale(resolved);
  }, []);

  // Apply :lang() typography in the same frame as the translated text.
  // A later effect can briefly wrap the mobile heading onto a third line.
  useLayoutEffect(() => {
    document.documentElement.lang = locale;
  }, [locale]);

  const value = useMemo<LocaleContextValue>(
    () => ({
      locale,
      chooseLocale: (value) => setLocale(resolveLocale(value)),
      translate: (key, params) => t(key, locale, params),
    }),
    [locale],
  );
  return (
    <LocaleContext.Provider value={value}>
      <title>{value.translate("meta_title")}</title>
      {children}
    </LocaleContext.Provider>
  );
}

/** The current locale and its `translate` function. */
export function useTranslation(): LocaleContextValue {
  return useContext(LocaleContext);
}
