"use client";

import { useScrollReveal } from "@/components/motion/useScrollReveal";

import { ChangeSection } from "./ChangeSection";
import { ClosingSection } from "./ClosingSection";
import { ControlSection } from "./ControlSection";
import { Hero } from "./Hero";
import { HowSection } from "./HowSection";
import { MomentsSection } from "./MomentsSection";
import { PricingSection } from "./PricingSection";
import { ProblemSection } from "./ProblemSection";
import { SectionDivider } from "./SectionDivider";

/**
 * The landing page's sections, in the order of its story: the promise, the
 * problem, how Aura solves it, the four ways it is used (with an example to
 * try), how it keeps up with change, why it can be trusted, what it costs,
 * and the way in. The page wraps them in the shared shell.
 */
export function LandingPage() {
  useScrollReveal();
  return (
    <>
      <Hero />
      <ProblemSection />
      <HowSection />
      <MomentsSection />
      <ChangeSection />
      <SectionDivider />
      <ControlSection />
      <PricingSection />
      <ClosingSection />
    </>
  );
}
