import { LandingPage } from "@/components/landing/LandingPage";

/** "/": the public landing page. Signed-in visitors are forwarded to /dashboard. */
export default function HomePage() {
  return <LandingPage />;
}
