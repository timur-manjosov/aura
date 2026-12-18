"use client";

import { getImageProps } from "next/image";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { BrandPicture } from "@/components/site/BrandPicture";
import { LinkButton } from "@/components/ui/Button";
import { StatusMark } from "@/components/ui/StatusMark";
import { IMAGES } from "@/lib/images";
import { LOGIN_PATH, SECTION_IDS } from "@/lib/site";

import styles from "./Hero.module.css";

/**
 * The width from which the hero image is the 3D render instead of the flat
 * one. Must match the `56rem` breakpoint in Hero.module.css: one pixel past it.
 */
const WIDE_HERO_MEDIA = "(min-width: 56.0625rem)";

/**
 * The hero image: hero-3d on wide screens, hero-flat on narrow ones.
 *
 * One `<picture>`, so a browser downloads exactly one of the two. Both show
 * the same ring, so one alt text fits both. The image is the page's largest
 * element, so it loads eagerly with high priority; every other image is lazy.
 */
function HeroVisual({ alt }: { alt: string }) {
  const common = { alt, sizes: "(max-width: 56rem) 80vw, 40rem", fill: true } as const;
  const wide = getImageProps({ ...common, src: IMAGES.hero3d.src }).props;
  const { props: narrow } = getImageProps({
    ...common,
    src: IMAGES.hero.src,
    loading: "eager",
    fetchPriority: "high",
  });
  return (
    <picture>
      <source media={WIDE_HERO_MEDIA} srcSet={wide.srcSet ?? wide.src} />
      {/* eslint-disable-next-line @next/next/no-img-element -- art direction needs <picture>; the props come from getImageProps */}
      <img {...narrow} alt={alt} className={styles.visualImage} />
    </picture>
  );
}

/**
 * Three example entries of a record, floating over the ring: the current
 * fact, the one it replaced (dashed, struck through), and a linked one.
 * Labelled as an invented example; no real server, channel or person.
 */
function HeroRecord() {
  const { translate } = useTranslation();
  return (
    <div className={styles.record}>
      <p className={styles.recordLabel}>{translate("hero_record_label")}</p>
      <div className={`${styles.entry} ${styles.entryCurrent}`}>
        <StatusMark status="current" label={translate("status_current")} />
        <div>
          <p className={styles.entryMeta}>{translate("hero_record_current_meta")}</p>
          <p className={styles.entryText}>{translate("hero_record_current")}</p>
        </div>
      </div>
      <div className={`${styles.entry} ${styles.entryOld}`}>
        <StatusMark status="outdated" label={translate("status_outdated")} />
        <div>
          <p className={styles.entryMeta}>{translate("hero_record_old_meta")}</p>
          <p className={`${styles.entryText} ${styles.struck}`}>{translate("hero_record_old")}</p>
        </div>
      </div>
      <div className={`${styles.entry} ${styles.entryLinked}`}>
        <span className={styles.linkTick} aria-hidden="true" />
        <StatusMark status="current" label={translate("status_current")} />
        <div>
          <p className={styles.entryMeta}>{translate("hero_record_linked_meta")}</p>
          <p className={styles.entryText}>{translate("hero_record_linked")}</p>
        </div>
      </div>
    </div>
  );
}

/**
 * The page's first screen and its only h1.
 *
 * The headline, one sentence of what Aura does, the two ways on, and the
 * promise that it never moderates. Beside it (below it on a phone) the ring
 * in a lit frame, with three example entries of a record that settle in one
 * after another as the page arrives.
 */
export function Hero() {
  const { translate } = useTranslation();
  return (
    <section className={styles.hero} aria-labelledby="hero-heading">
      <div className={styles.texture} aria-hidden="true">
        <BrandPicture name="backgroundTexture" sizes="100vw" fill className={styles.textureImage} />
      </div>
      <div className={styles.inner}>
        <div className={styles.content}>
          <p className={`${styles.eyebrow} enter`}>
            <span className={styles.eyebrowRing} aria-hidden="true" />
            {translate("hero_eyebrow")}
          </p>
          <h1 id="hero-heading" className={`${styles.title} enter`} style={{ "--reveal-order": 1 } as Record<string, number>}>
            {translate("hero_title")}
          </h1>
          <p className={`${styles.body} enter`} style={{ "--reveal-order": 2 } as Record<string, number>}>
            {translate("hero_body")}
          </p>
          <div className={`${styles.actions} enter`} style={{ "--reveal-order": 3 } as Record<string, number>}>
            <LinkButton href={LOGIN_PATH} plain>
              {translate("hero_cta_primary")}
            </LinkButton>
            <LinkButton href={`#${SECTION_IDS.how}`} variant="secondary" plain>
              {translate("hero_cta_secondary")}
            </LinkButton>
          </div>
          <p className={`${styles.note} enter`} style={{ "--reveal-order": 4 } as Record<string, number>}>
            <span className={styles.noteMark} aria-hidden="true" />
            {translate("hero_note")}
          </p>
        </div>
        <div className={styles.stage}>
          <div className={styles.halo} aria-hidden="true" />
          <div className={styles.visual}>
            <HeroVisual alt={translate("image_alt_hero")} />
          </div>
          <HeroRecord />
        </div>
      </div>
    </section>
  );
}
