"use client";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { revealProps } from "@/components/motion/useScrollReveal";
import { BrandPicture } from "@/components/site/BrandPicture";
import { Section } from "@/components/ui/Section";

import styles from "./landing.module.css";

/** How many repeated-question shapes the scroll picture draws. */
const SCROLL_LINES = 7;

/**
 * Why Aura exists: what was said once is lost in the scroll, and the same
 * questions come back. Beside the words, a quiet picture of that scroll: the
 * same question shape again and again, fading upwards. It is decoration and
 * carries no text.
 */
export function ProblemSection() {
  const { translate } = useTranslation();
  return (
    <>
      <Section
        id="problem"
        index={1}
        eyebrow={translate("problem_eyebrow")}
        title={translate("problem_title")}
        subtitle={translate("problem_body")}
        aside={
          <div className={styles.scroll} aria-hidden="true" {...revealProps(1)}>
            {Array.from({ length: SCROLL_LINES }, (_, index) => (
              <div key={index} className={`${styles.scrollLine} ${index % 3 === 1 ? styles.scrollAsk : ""}`}>
                <span className={styles.scrollAvatar} />
                <span className={styles.scrollBar} style={{ width: `${48 + ((index * 17) % 40)}%` }} />
                {index % 3 === 1 && <span className={styles.scrollQuestion}>?</span>}
              </div>
            ))}
          </div>
        }
      />
      <div className={styles.band}>
        <BrandPicture name="cityNight" sizes="100vw" className={styles.bandImage} />
      </div>
    </>
  );
}
