import { BrandPicture } from "@/components/site/BrandPicture";

import styles from "./landing.module.css";

/** The cipher band between two sections; decorative, so it has no alt text. */
export function SectionDivider() {
  return (
    <div className={`${styles.band} ${styles.divider}`} aria-hidden="true">
      <BrandPicture name="dividerCipher" sizes="100vw" className={styles.bandImage} />
    </div>
  );
}
