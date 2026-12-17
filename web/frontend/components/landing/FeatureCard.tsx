"use client";

import type { ReactNode } from "react";

import { BrandPicture } from "@/components/site/BrandPicture";
import { Card } from "@/components/ui/Card";
import { CodeChip } from "@/components/ui/CodeChip";
import type { ImageName } from "@/lib/images";

import styles from "./landing.module.css";

type FeatureCardProps = {
  title: string;
  body: string;
  image?: ImageName;
  /** The slash command behind the feature, shown as typed in Discord. */
  command?: string;
  /** Extra content under the text, e.g. a status example. */
  children?: ReactNode;
  /** The card's place in its grid, for the staggered fade-in on scroll. */
  order?: number;
};

/** One feature: an illustration, a heading, a command and a short explanation. */
export function FeatureCard({ title, body, image, command, children, order = 0 }: FeatureCardProps) {
  return (
    <Card as="li" className={styles.featureCard} revealOrder={order}>
      {image && (
        <BrandPicture name={image} sizes="(max-width: 40rem) 100vw, 24rem" className={styles.featureImage} />
      )}
      <div className={styles.featureText}>
        <h3 className={styles.featureTitle}>{title}</h3>
        {command && (
          <p>
            <CodeChip command={command} />
          </p>
        )}
        <p className={styles.featureBody}>{body}</p>
        {children}
      </div>
    </Card>
  );
}
