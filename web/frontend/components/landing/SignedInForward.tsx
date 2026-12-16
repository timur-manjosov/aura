"use client";

import { useEffect } from "react";

import { fetchCurrentUser } from "@/lib/api";
import { DASHBOARD_PATH } from "@/lib/site";

/**
 * Sends a signed-in visitor from "/" to the dashboard.
 *
 * The backend returns every browser to "/" -- after Discord login, after
 * Stripe Checkout (`/?checkout=success|cancelled`) and from the billing
 * portal -- and that target is fixed backend configuration this change does
 * not touch. Before the landing page, "/" was the dashboard, so a signed-in
 * user must still end up there:
 *
 *  - a `checkout` parameter can only come from a Stripe return, so it is
 *    forwarded at once, query intact, and the dashboard shows the notice;
 *  - otherwise the same /api/me call the dashboard makes decides: signed in
 *    goes to the dashboard, anything else (signed out, backend down) stays
 *    on the landing page, which works without a session.
 *
 * `replace` rather than `assign`, so the Back button does not return to a
 * page that would forward again.
 */
export function SignedInForward() {
  useEffect(() => {
    const { search } = window.location;
    if (new URLSearchParams(search).has("checkout")) {
      window.location.replace(`${DASHBOARD_PATH}${search}`);
      return;
    }
    let cancelled = false;
    void fetchCurrentUser().then((result) => {
      if (!cancelled && result.kind === "ok") {
        window.location.replace(DASHBOARD_PATH);
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);
  return null;
}
