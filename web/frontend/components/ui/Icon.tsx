const paths = {
  moon: "M20 14A9 9 0 0 1 10 3a9 9 0 1 0 10 11Z",
  sun: "M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0",
  right: "M4 12h16m-7-7 7 7-7 7",
  up: "M5 19 19 5M6 5h13v13",
  down: "m6 9 6 6 6-6",
  next: "m9 6 6 6-6 6",
  check: "m4 12 5 5L20 6",
  book: "M12 6C8 3 4 4 2 4v15q5-1 10 1 5-2 10-1V4q-5-1-10 2v14",
  stack: "m2 7 10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5",
  shield: "M12 2q-4 3-9 3v6q0 7 9 11 9-4 9-11V5q-5 0-9-3Zm-4 10 3 3 5-6",
  search: "M18 10.5A7.5 7.5 0 1 1 3 10.5a7.5 7.5 0 1 1 15 0Zm-2 5.5 5 5",
  grid: "M3 3h7v7H3Zm0 11h7v7H3Zm11 0h7v7h-7Zm0-11h7v7h-7Z",
  review: "M19 11v9H4V5h10M9 10l4 4 9-10",
  setup: "M3 7h3m4 0h11M3 17h11m4 0h3M6 4h4v6H6Zm8 10h4v6h-4Z",
  card: "M2 5h20v14H2Zm0 5h20M6 15h3",
  source: "M10 14a5 5 0 0 1 0-7l3-3a5 5 0 1 1 7 7l-2 2m-4-3a5 5 0 0 1 0 7l-3 3a5 5 0 0 1-7-7l2-2",
  chat: "M3 4h18v13H9l-6 4Zm5 5h8m-8 4h5",
  globe: "M22 12a10 10 0 1 0-20 0 10 10 0 0 0 20 0M2 12h20M12 2q-9 10 0 20 9-10 0-20",
  clock: "M22 12a10 10 0 1 0-20 0 10 10 0 0 0 20 0M12 7v5l3 2",
  replay: "M4 10a8.5 8.5 0 1 1 1 7M4 4v6h6",
  play: "M6 4v16l13-8Z",
  pause: "M8 5v14m8-14v14",
  menu: "M3 7h18M3 17h18",
  exit: "M10 4H4v16h6m-1-8h12m-5-5 5 5-5 5",
  server: "M3 4h18v6H3Zm0 10h18v6H3ZM7 7h.5M7 17h.5",
  bolt: "M14 2 4 14h7l-1 8 10-12h-7Z",
  forward: "M5 5l10 7-10 7ZM19 5v14",
  list: "M8 5h13M8 12h13M8 19h13M3 5h.3M3 12h.3M3 19h.3",
  discord: "M5 4.7Q7 3.6 9 3.5L9.7 5Q12 4.6 14.3 5L15 3.5Q17 3.6 19 4.7Q23 10 23 17Q21 19 17 20.5L15.5 18.3L17.6 17L17 16.6Q12 19 7 16.6L6.4 17L8.5 18.3L7 20.5Q3 19 1 17Q1 10 5 4.7ZM7 12.5a1.8 2.2 0 1 0 3.6 0 1.8 2.2 0 1 0-3.6 0M13.4 12.5a1.8 2.2 0 1 0 3.6 0 1.8 2.2 0 1 0-3.6 0",
} as const;

export type IconName = keyof typeof paths;

export function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  return (
    <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none"
      stroke="currentColor" strokeWidth={name === "pause" ? 3 : 1.75} strokeLinecap="round" strokeLinejoin="round">
      {name === "discord" ? (
        <path fill="currentColor" fillRule="evenodd" stroke="none" d={paths.discord} />
      ) : <path d={paths[name]} />}
    </svg>
  );
}
