"use client";

import { PageShell } from "@/components/site/PageShell";

import { ChangeSection } from "./ChangeSection";
import { ClosingSection } from "./ClosingSection";
import { ControlSection } from "./ControlSection";
import { Hero } from "./Hero";
import { MomentsSection } from "./MomentsSection";
import { PricingSection } from "./PricingSection";
import { ProblemSection } from "./ProblemSection";
import { SectionDivider } from "./SectionDivider";
import { SignedInForward } from "./SignedInForward";

/** The landing page at "/", in reading order. */
export function LandingPage() {
  return (
    <PageShell>
      <SignedInForward />
      <Hero />
      <ProblemSection />
      <MomentsSection />
      <ChangeSection />
      <SectionDivider />
      <ControlSection />
      <PricingSection />
      <ClosingSection />
    </PageShell>
  );
}
