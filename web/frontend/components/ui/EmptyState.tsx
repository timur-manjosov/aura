import Image from "next/image";
import type { ReactNode } from "react";

import { IMAGES } from "@/lib/images";

import styles from "./EmptyState.module.css";

type EmptyStateProps = {
  title: string;
  body: string;
  /** Translated alt text for the illustration (states/empty-no-facts). */
  imageAlt: string;
  /** An optional action, such as a button. */
  children?: ReactNode;
  /** Heading level, so the state fits the outline of the page it appears on. */
  headingLevel?: "h2" | "h3";
};

/** What a list shows when it has nothing in it yet: an illustration, a title, an explanation. */
export function EmptyState({
  title,
  body,
  imageAlt,
  children,
  headingLevel: Heading = "h3",
}: EmptyStateProps) {
  const image = IMAGES.emptyNoFacts;
  return (
    <div className={styles.empty}>
      <Image
        className={styles.image}
        src={image.src}
        width={image.width}
        height={image.height}
        alt={imageAlt}
        sizes="12rem"
      />
      <Heading className={styles.title}>{title}</Heading>
      <p className={styles.body}>{body}</p>
      {children}
    </div>
  );
}
