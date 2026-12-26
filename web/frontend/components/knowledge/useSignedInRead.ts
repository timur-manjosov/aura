"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { fetchCurrentUser, type ApiResult, type CurrentUser } from "@/lib/api";

/** What a page read is at: under way, signed out, refused with a code, or here. */
export type ReadState<T> =
  | { status: "loading" }
  | { status: "signed-out" }
  | { status: "error"; code: string }
  | { status: "ready"; value: T };

/**
 * Read the signed-in user, then `load`, and keep only the newest answer.
 *
 * `load` must be stable (useCallback): a new `load` starts a new read. An
 * answer that arrives after a newer read started is dropped, so switching
 * a filter twice quickly never shows the first filter's facts under the
 * second one's label.
 */
export function useSignedInRead<T>(load: () => Promise<ApiResult<T>>) {
  const [user, setUser] = useState<CurrentUser | null>(null);
  const [state, setState] = useState<ReadState<T>>({ status: "loading" });
  const generation = useRef(0);

  const reload = useCallback(async () => {
    generation.current += 1;
    const mine = generation.current;
    setState({ status: "loading" });
    let me: CurrentUser | null = null;
    let next: ReadState<T>;
    try {
      const who = await fetchCurrentUser();
      if (who.kind === "error") {
        next = who.code === "not_authenticated" ? { status: "signed-out" } : { status: "error", code: who.code };
      } else {
        me = who.value;
        const result = await load();
        next =
          result.kind === "ok"
            ? { status: "ready", value: result.value }
            : result.code === "not_authenticated"
              ? { status: "signed-out" }
              : { status: "error", code: result.code };
      }
    } catch {
      next = { status: "error", code: "error_generic" };
    }
    if (mine === generation.current) {
      setUser(me);
      setState(next);
    }
  }, [load]);

  useEffect(() => {
    void reload();
  }, [reload]);

  // A read or a write may end the session after /me has already succeeded.
  return { user: state.status === "signed-out" ? null : user, state, setState, reload };
}
