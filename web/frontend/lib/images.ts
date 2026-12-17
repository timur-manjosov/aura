/**
 * Every brand image the site shows, with its intrinsic size and the
 * translation key of its alt text.
 *
 * The sizes are copied from docs/brand/manifest.json (which the Docker build
 * context does not include) and were checked against the files themselves.
 * Passing them to next/image reserves the image's box before it loads, so
 * nothing on the page moves when it arrives.
 *
 * `altKey` is null for the purely decorative images: those are rendered with
 * `alt=""` so assistive technology skips them.
 */

export type BrandImage = {
  src: string;
  width: number;
  height: number;
  altKey: string | null;
};

function image(path: string, width: number, height: number, altKey: string | null): BrandImage {
  return { src: `/images/${path}`, width, height, altKey };
}

export const IMAGES = {
  hero: image("hero/hero-flat.webp", 1920, 1080, "image_alt_hero"),
  // The wide-screen hero (Hero.tsx): the same ring, rendered in brushed gold.
  // Shares the hero's alt text, which describes what both images show.
  hero3d: image("hero/hero-3d.webp", 1920, 1080, "image_alt_hero"),
  backgroundTexture: image("sections/background-texture.webp", 1920, 1080, null),
  dividerCipher: image("sections/divider-cipher.webp", 1920, 525, null),
  cityNight: image("sections/city-night.webp", 1920, 584, "image_alt_city_night"),
  ask: image("features/ask.webp", 1600, 1200, "image_alt_ask"),
  proactive: image("features/proactive.webp", 1600, 1200, "image_alt_proactive"),
  onboarding: image("features/onboarding.webp", 1600, 1200, "image_alt_onboarding"),
  digest: image("features/digest.webp", 1600, 1200, "image_alt_digest"),
  supersession: image("features/supersession.webp", 1920, 1080, "image_alt_supersession"),
  sources: image("features/sources.webp", 1600, 1200, "image_alt_sources"),
  linkedFacts: image("features/linked-facts.webp", 1600, 1200, "image_alt_linked_facts"),
  review: image("features/review.webp", 1600, 1200, "image_alt_review"),
  backfill: image("features/backfill.webp", 1600, 1200, "image_alt_backfill"),
  privacy: image("trust/privacy.webp", 1600, 1200, "image_alt_privacy"),
  languages: image("trust/languages.webp", 1600, 1200, "image_alt_languages"),
  selfHosting: image("trust/self-hosting.webp", 1600, 1200, "image_alt_self_hosting"),
  pricingTiers: image("pricing/tiers.webp", 1920, 1080, "image_alt_pricing"),
  emptyNoFacts: image("states/empty-no-facts.webp", 1600, 1200, "image_alt_empty"),
  notFound: image("states/not-found-404.webp", 1920, 1080, "image_alt_not_found"),
} as const satisfies Record<string, BrandImage>;

export type ImageName = keyof typeof IMAGES;
