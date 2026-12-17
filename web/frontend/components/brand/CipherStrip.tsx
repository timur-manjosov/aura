/**
 * A short row of squares in the three fact shapes: the site's one cipher-like
 * ornament.
 *
 * Deliberately recognisable as decoration rather than data: it is built from
 * the brand's own shapes (solid, dashed, outlined), never from digits or hex,
 * so it cannot be mistaken for a real hash, key or fingerprint, and it claims
 * nothing about cryptography. The pattern is a fixed constant, so the server
 * and the browser render the same thing. Static: it never moves.
 */

/** `s` solid, `d` dashed, `o` outlined, `.` a gap. */
const PATTERN = "sso.dso.ssd.o.sds.ods.s.osd.sso.d.ssod.s.dso" as const;

/** One cell's pitch and the square inside it, in viewBox units. */
const CELL = 10;
const SQUARE = 6;
const INSET = (CELL - SQUARE) / 2;

type CipherStripProps = {
  className?: string;
};

export function CipherStrip({ className }: CipherStripProps) {
  const cells = Array.from(PATTERN);
  return (
    <svg
      className={className}
      viewBox={`0 0 ${cells.length * CELL} ${CELL}`}
      aria-hidden="true"
      focusable="false"
      preserveAspectRatio="xMinYMid meet"
    >
      {cells.map((cell, position) => {
        if (cell === ".") {
          return null;
        }
        const x = position * CELL + INSET;
        if (cell === "s") {
          return <rect key={position} x={x} y={INSET} width={SQUARE} height={SQUARE} rx="0.6" fill="#b8860b" opacity="0.7" />;
        }
        return (
          <rect
            key={position}
            x={x + 0.5}
            y={INSET + 0.5}
            width={SQUARE - 1}
            height={SQUARE - 1}
            rx="0.6"
            fill="none"
            stroke={cell === "d" ? "#b8860b" : "#8f8f8f"}
            strokeWidth="0.9"
            strokeDasharray={cell === "d" ? "1.4 1.2" : undefined}
            opacity="0.7"
          />
        );
      })}
    </svg>
  );
}
