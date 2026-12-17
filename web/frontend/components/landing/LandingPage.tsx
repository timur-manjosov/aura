"use client";

import { useScrollReveal } from "@/components/motion/useScrollReveal";

import { ChangeSection } from "./ChangeSection";
import { ClosingSection } from "./ClosingSection";
import { ControlSection } from "./ControlSection";
import { Hero } from "./Hero";
import { MomentsSection } from "./MomentsSection";
import { PricingSection } from "./PricingSection";
import { ProblemSection } from "./ProblemSection";
import { SectionDivider } from "./SectionDivider";

/** The landing page's sections, in reading order. The page wraps them in the shared shell. */
export function LandingPage() {
  useScrollReveal();
  return (
    <>
      <Hero />
      <ProblemSection />
      <MomentsSection />
      <ChangeSection />
      <SectionDivider />
      <ControlSection />
      <PricingSection />
      <ClosingSection />
    </>
  );
}
