import { Suspense } from "react";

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
    <Suspense fallback={null}>
      <SetupRoute />
    </Suspense>
  );
}
