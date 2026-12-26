import { useId } from "react";

import styles from "./AskDemo.module.css";

/** Isometric drawing from the approved demo. The adjacent steps carry its meaning. */
export function DistillScene() {
  const pattern = useId();
  return (
    <div className={styles.drawing} aria-hidden="true">
      <span className={styles.wire} />
      <svg className={styles.art} viewBox="0 0 360 310" fill="none" aria-hidden="true">
        <defs>
          <pattern id={pattern} width="5" height="4" patternUnits="userSpaceOnUse">
            <path d="M0 4 5 0" stroke="#51efba" opacity=".29" strokeWidth=".8" />
          </pattern>
        </defs>
        <g stroke="#42766b" strokeDasharray="2 5">
          <path d="M41 78V227M319 78V227M180 11V299M82 61V249M278 61V249" />
          <path d="M6 100 180 13 354 100M6 210 180 297 354 210" />
        </g>
        <path stroke="#71a496" d="M14 69h10m-5-5v10M336 69h10m-5-5v10M14 241h10m-5-5v10M336 241h10m-5-5v10" />
        {[2, 1, 0].map((n) => (
          <g key={n} transform={`translate(180 ${82 + n * 71})`}>
            <g className={styles.layer} data-layer={n}>
              <path d="M-124 0V6L0 68 124 6V0" fill="#134335" stroke="#52c89e" />
              <path d="M-124 0 0-62 124 0 0 62Z" fill={["#134037", "#12604c", "#0c2624"][n]}
                fillOpacity=".92" stroke={n === 2 ? "#46bd98" : "#8affdd"} strokeWidth="1.2" />
              <path d="M-124 0 0-62 124 0 0 62Z" fill={`url(#${pattern})`} />
              <path d="M-110 0 0-55 110 0 0 55Z" stroke="#65e5bd" opacity=".4" />
              <path d="M-124 0 0 62 124 0" stroke="#a2ffe2" strokeWidth="2" />
              <g transform="matrix(.92 .46 -.92 .46 0 0)" stroke="#a6ffdf" strokeWidth="2.2">
                {n === 0 ? (
                  <>
                    <path d="M-41-29H41V29H-41Z" fill="#103c34" />
                    <path d="M-29-14H27M-29-1H27M-29 12H6" strokeWidth="5" />
                  </>
                ) : n === 1 ? (
                  <path d="M-10-28V28M10-28V28M-28-10H28M-28 10H28" strokeWidth="7" />
                ) : (
                  <path d="M-35-23H-6V-3H-35ZM5-23H34V-3H5ZM-35 5H-6V24H-35ZM5 5H34V24H5Z" />
                )}
              </g>
            </g>
          </g>
        ))}
        <path fill="#51efba" d="M37 149h8v8h-8zM315 149h8v8h-8zM178 8h4v4h-4zM178 298h4v4h-4z" />
      </svg>
      <span className={`${styles.wire} ${styles.end}`} />
    </div>
  );
}
