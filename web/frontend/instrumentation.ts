/** Fixed, bounded server diagnostics. No browser or development interception. */
const WINDOW_MS = 5 * 60 * 1000;

const actions = {
  UPSTREAM: "Check backend readiness and the internal network.",
  STORAGE: "Check free space and permissions.",
  RUNTIME: "Check frontend health and the deployed build.",
} as const;

type Category = keyof typeof actions;
type EventSink = (...args: unknown[]) => void;

function category(args: readonly unknown[]): Category {
  for (const arg of args) {
    if (!(arg instanceof Error)) continue;
    const code: unknown = Object.getOwnPropertyDescriptor(arg, "code")?.value;
    switch (code) {
      case "ECONNREFUSED":
      case "ECONNRESET":
      case "ETIMEDOUT":
      case "EAI_AGAIN":
      case "ENOTFOUND":
      case "EHOSTUNREACH":
        return "UPSTREAM";
      case "ENOSPC":
      case "EACCES":
      case "EROFS":
        return "STORAGE";
    }
  }
  return "RUNTIME";
}

function events(write: EventSink, severity: string): EventSink {
  // At most one timer stamp and count per category, with no request state.
  const windows = new Map<Category, { since: number; suppressed: number }>();
  return (...args) => {
    const key = category(args);
    const now = performance.now();
    const previous = windows.get(key);
    if (previous && now - previous.since < WINDOW_MS) {
      previous.suppressed += 1;
      return;
    }
    windows.set(key, { since: now, suppressed: 0 });
    write(
      `${severity} [FRONTEND_${key}] ${actions[key]} Suppressed repeats: ${previous?.suppressed ?? 0}`,
    );
  };
}

let installed = false;

/** Next runs this hook before the Node server starts accepting requests. */
export function register(): void {
  if (
    process.env.NEXT_RUNTIME !== "nodejs" ||
    process.env.NODE_ENV !== "production" ||
    installed
  ) {
    return;
  }
  installed = true;
  console.error = events(console.error.bind(console), "OPERATOR ALARM");
  console.warn = events(console.warn.bind(console), "WARNING");
}
