"use client";

import { useScrollReveal } from "@/components/motion/useScrollReveal";

import { ControlSection } from "./ControlSection";
import { Hero } from "./Hero";
import { MomentsSection } from "./MomentsSection";
import { PricingSection } from "./PricingSection";

export function LandingPage() {
  useScrollReveal();
  return (
    <>
      <Hero />
      <MomentsSection />
      <ControlSection />
      <PricingSection />
    </>
  );
}
