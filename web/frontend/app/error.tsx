"use client";

import { ErrorView } from "@/components/states/ErrorView";

/**
 * Any page that fails while rendering, inside the root layout (so the
 * reader's language and the site's styles are already in place).
 */
export default function PageError({ retry }: { error: Error & { digest?: string }; retry: () => void }) {
  return <ErrorView onRetry={retry} withShell />;
}
