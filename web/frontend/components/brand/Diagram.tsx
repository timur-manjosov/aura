/** The same sliced plane in the privacy panel and the server health panel. */
export function Diagram({ count = 12 }: { count?: number }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 300 180" width="100%" fill="none" stroke="currentColor">
      <path opacity=".28" strokeDasharray="2 5" d="M5 10H295V170H5ZM5 90H295M150 0V180M45 10V170M255 10V170" />
      {Array.from({ length: count }, (_, i) => (
        <path key={i} d={`M${18 + i * 14} 143l60-106h${65 - i * 3}l-60 106Z`} opacity={0.15 + 0.8 * i / count} />
      ))}
      <path fill="currentColor" d="M196 143l60-106h24l-60 106Z" />
      <path d="M0 10h10M5 5v10M290 170h10m-5-5v10" />
    </svg>
  );
}
