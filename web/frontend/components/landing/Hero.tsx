"use client";

import { getImageProps } from "next/image";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { BrandPicture } from "@/components/site/BrandPicture";
import { LinkButton } from "@/components/ui/Button";
import { IMAGES } from "@/lib/images";
import { LOGIN_PATH, SECTION_IDS } from "@/lib/site";

import { KnowledgeChain } from "./KnowledgeChain";
import styles from "./Hero.module.css";

/**
 * The width from which the hero image sits behind the text instead of below
 * it. Must match the `56rem` breakpoint in Hero.module.css: one pixel past it.
 */
const WIDE_HERO_MEDIA = "(min-width: 56.0625rem)";

/**
 * The hero image: hero-3d on wide screens, hero-flat on narrow ones.
 *
 * One `<picture>`, so a browser downloads exactly one of the two. On a wide
 * screen the brushed 3D ring sits on the right, behind the free left side
 * that carries the text; it reads as the calm, physical "vault" object the
 * brand asks for. On a narrow screen the image moves under the text, small,
 * where the 3D render's fine shading is lost and the flat version's crisp
 * ring and orbit squares read better. Both show the same ring, so one alt
 * text fits both. The image is the page's largest element, so it loads
 * eagerly with high priority; every other image is lazy.
 */
function HeroVisual({ alt }: { alt: string }) {
  const common = { alt, sizes: "100vw", fill: true } as const;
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
 * The page's first screen and its only h1.
 *
 * Both hero images leave their left side free for the headline (manifest
 * notes), so on wide screens the image is the section's background with the
 * text on that free side. On narrow screens there is no free side; the image
 * moves below the text instead of sitting behind it, so the text never needs
 * an overlay to stay readable. Under the calls to action, the knowledge-chain
 * scene shows in motion what the text says.
 */
export function Hero() {
  const { translate } = useTranslation();
  return (
    <section className={styles.hero} aria-labelledby="hero-heading">
      <div className={styles.texture}>
        <BrandPicture name="backgroundTexture" sizes="100vw" fill className={styles.textureImage} />
      </div>
      <div className={styles.visual}>
        <HeroVisual alt={translate("image_alt_hero")} />
      </div>
      <div className={`${styles.content} enter`}>
        <p className={styles.eyebrow}>
          <span className={styles.eyebrowMark} aria-hidden="true" />
          {translate("hero_eyebrow")}
        </p>
        <h1 id="hero-heading" className={styles.title}>
          {translate("hero_title")}
        </h1>
        <p className={styles.body}>{translate("hero_body")}</p>
        <div className={styles.actions}>
          <LinkButton href={LOGIN_PATH} plain>{translate("hero_cta_primary")}</LinkButton>
          <LinkButton href={`#${SECTION_IDS.features}`} variant="secondary" plain>
            {translate("hero_cta_secondary")}
          </LinkButton>
        </div>
        <p className={styles.note}>{translate("hero_note")}</p>
        <KnowledgeChain caption={translate("hero_chain_caption")} />
      </div>
    </section>
  );
}
