import { useId } from "react";

type AuraMarkProps = {
  /** Rendered width and height in CSS pixels. */
  size?: number;
  /** Translated accessible name; omit when the mark sits next to the word "Aura". */
  title?: string;
};

/**
 * The Aura logo as inline SVG: an open ring with a solid square in its gap.
 *
 * Drawn rather than loaded from brand/aura-logo-1024.png because the header
 * needs it at 28px: the PNG is 688 KB, while this is a few hundred bytes,
 * stays sharp at any size and needs no request. The geometry follows the
 * logo: ring centre slightly below the middle, a gap of about 50 degrees at
 * the upper right, the square turned 45 degrees inside it.
 */
export function AuraMark({ size = 28, title }: AuraMarkProps) {
  // Several marks can share a page; each needs its own gradient id.
  const gradientId = `aura-mark-gradient-${useId().replace(/:/g, "")}`;
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      role={title ? "img" : undefined}
      aria-hidden={title ? undefined : true}
      focusable="false"
    >
      {title && <title>{title}</title>}
      <defs>
        <linearGradient id={gradientId} x1="8" y1="10" x2="56" y2="58" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#8a6414" />
          <stop offset="0.45" stopColor="#b8860b" />
          <stop offset="1" stopColor="#f5c542" />
        </linearGradient>
      </defs>
      <path
        d="M46.095 28.87 A15 15 0 1 1 37.13 19.905"
        fill="none"
        stroke={`url(#${gradientId})`}
        strokeWidth="5.5"
      />
      <rect
        x="39.607"
        y="20.393"
        width="6"
        height="6"
        transform="rotate(45 42.607 23.393)"
        fill={`url(#${gradientId})`}
      />
    </svg>
  );
}
