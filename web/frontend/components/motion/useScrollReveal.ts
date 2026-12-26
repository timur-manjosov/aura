"use client";

import { useEffect } from "react";

/**
 * Fade sections in once as they scroll into view.
 *
 * An element opts in with `data-reveal=""` (see `revealProps`). After mount,
 * this hook marks every such element that is still below the fold as
 * "hidden" and reveals it the first time it intersects the viewport; elements
 * already on screen are left alone, so nothing visible blinks out and back.
 * The styles live in app/globals.css, inside a `prefers-reduced-motion:
 * no-preference` query.
 *
 * Content never depends on this: without JavaScript, without
 * IntersectionObserver, or for a reader who asked for less motion, no
 * element is ever marked hidden.
 */
export function useScrollReveal(): void {
  useEffect(() => {
    if (typeof IntersectionObserver === "undefined") {
      return;
    }
    if (window.matchMedia(REDUCED_MOTION_QUERY).matches) {
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!document.hidden && entry.isIntersecting) {
            (entry.target as HTMLElement).dataset.reveal = "shown";
            observer.unobserve(entry.target);
          }
        }
      },
      { rootMargin: REVEAL_ROOT_MARGIN, threshold: 0 },
    );
    const waiting = Array.from(document.querySelectorAll<HTMLElement>(PENDING_SELECTOR));
    const fold = window.innerHeight;
    for (const element of waiting) {
      if (element.getBoundingClientRect().top < fold) {
        element.dataset.reveal = "shown";
        continue;
      }
      element.dataset.reveal = "hidden";
      observer.observe(element);
    }
    function visibility() {
      observer.disconnect();
      if (!document.hidden) {
        for (const element of waiting) {
          if (element.dataset.reveal === "hidden") observer.observe(element);
        }
      }
    }
    document.addEventListener("visibilitychange", visibility);
    if (document.hidden) observer.disconnect();
    return () => {
      document.removeEventListener("visibilitychange", visibility);
      observer.disconnect();
      // A remount (React's strict mode runs effects twice in development)
      // must find these again, or they would stay transparent for good.
      for (const element of waiting) {
        if (element.dataset.reveal === "hidden") {
          element.dataset.reveal = "";
        }
      }
    };
  }, []);
}

/** The props that opt an element in, with its place in a staggered group. */
export function revealProps(order = 0): { "data-reveal": ""; style: Record<string, number> } {
  return {
    "data-reveal": "",
    style: { "--reveal-order": Math.max(0, Math.min(Math.trunc(order), MAX_REVEAL_ORDER)) },
  };
}

/** The style that staggers an element's mount entrance (the `.enter` class). */
export function enterStyle(order: number): Record<string, number> {
  return { "--reveal-order": Math.max(0, Math.min(Math.trunc(order), MAX_REVEAL_ORDER)) };
}

const REDUCED_MOTION_QUERY = "(prefers-reduced-motion: reduce)";
const PENDING_SELECTOR = '[data-reveal=""]';
/** Reveal a little before the element's top edge reaches the bottom of the screen. */
const REVEAL_ROOT_MARGIN = "0px 0px -6% 0px";
/** The last stagger step; anything later starts with it, so long lists never wait. */
export const MAX_REVEAL_ORDER = 6;
