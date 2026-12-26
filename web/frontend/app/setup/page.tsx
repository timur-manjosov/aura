import { Suspense } from "react";

import { PageShell } from "@/components/site/PageShell";
import { Container } from "@/components/ui/Container";
import { Skeleton } from "@/components/ui/Skeleton";
import { DEFAULT_LOCALE, t } from "@/lib/locales";
import { SetupRoute } from "@/components/setup/SetupRoute";

/**
 * "/setup": the setup overview; "/setup?guild=<id>": one server's setup.
 *
 * The query parameter is read on the client (useSearchParams), so the page
 * is prerendered as a shell and needs the Suspense boundary Next requires
 * around that hook. Everything inside depends on the session cookie, like
 * the dashboard on "/".
 */
export default function SetupPage() {
  return (
    <Suspense fallback={
      <PageShell mode="app">
        <Container><Skeleton label={t("loading", DEFAULT_LOCALE)} shape="panel" /></Container>
      </PageShell>
    }>
      <SetupRoute />
    </Suspense>
  );
}
