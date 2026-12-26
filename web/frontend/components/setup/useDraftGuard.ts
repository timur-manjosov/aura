"use client";

import { useEffect } from "react";

/** Full document navigation and client-side links must both respect an unsaved setup. */
export function useDraftGuard(dirty: boolean, message: string) {
  useEffect(() => {
    if (!dirty) return;
    function leave(event: BeforeUnloadEvent) {
      event.preventDefault();
      event.returnValue = true;
    }
    function follow(event: MouseEvent) {
      if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      if (!(event.target instanceof Element)) return;
      if (!event.target.closest("[data-sign-out]")) {
        const link = event.target.closest("a");
        if (!link || link.target === "_blank" || link.origin !== location.origin) return;
        if (link.pathname === location.pathname && link.search === location.search) return;
      }
      if (!window.confirm(message)) {
        event.preventDefault();
        event.stopPropagation();
      }
    }
    window.addEventListener("beforeunload", leave);
    document.addEventListener("click", follow, true);
    return () => {
      window.removeEventListener("beforeunload", leave);
      document.removeEventListener("click", follow, true);
    };
  }, [dirty, message]);
}
