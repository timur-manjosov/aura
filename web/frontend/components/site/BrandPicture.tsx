"use client";

import Image from "next/image";

import { useTranslation } from "@/components/i18n/LocaleProvider";
import { IMAGES } from "@/lib/images";
import type { ImageName } from "@/lib/images";

type BrandPictureProps = {
  name: ImageName;
  /** The width the image is shown at, for the browser's choice of when to load it. */
  sizes: string;
  className?: string;
  /** Only the hero: preloaded and loaded eagerly (Next 16 renamed `priority` to `preload`). */
  preload?: boolean;
  /** Fill the positioned parent instead of using the image's own size. */
  fill?: boolean;
};

/**
 * One image from public/images, with its size and translated alt text taken
 * from the registry in lib/images.ts. Decorative images (no alt key) get
 * `alt=""`, so assistive technology skips them.
 */
export function BrandPicture({ name, sizes, className, preload = false, fill = false }: BrandPictureProps) {
  const { translate } = useTranslation();
  const image = IMAGES[name];
  const alt = image.altKey === null ? "" : translate(image.altKey);
  if (fill) {
    return <Image className={className} src={image.src} alt={alt} sizes={sizes} preload={preload} fill />;
  }
  return (
    <Image
      className={className}
      src={image.src}
      width={image.width}
      height={image.height}
      alt={alt}
      sizes={sizes}
      preload={preload}
    />
  );
}
