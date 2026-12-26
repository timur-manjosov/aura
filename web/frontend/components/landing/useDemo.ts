"use client";

import { useEffect, useRef, useState } from "react";

const STARTS = [0, 1250, 3180, 5500];
const END = 8200;

/** One finite run. A paused or off-screen demo owns no pending animation frame. */
export function useDemo() {
  const panel = useRef<HTMLElement>(null);
  const progress = useRef<HTMLDivElement>(null);
  const elapsed = useRef(END);
  const [step, setStep] = useState(3);
  const [reduced, setReduced] = useState(false);
  const [running, setRunning] = useState(false);
  const [visible, setVisible] = useState(false);
  const playing = running && visible && !reduced;

  function seek(index: number, play = false) {
    elapsed.current = index === 3 ? END : STARTS[index];
    setStep(index);
    setRunning(play);
    if (progress.current) progress.current.style.transform = `scaleX(${elapsed.current / END})`;
  }

  useEffect(() => {
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const element = panel.current;
    if (!element) return;
    let inView = typeof IntersectionObserver === "undefined";
    const update = () => setVisible(inView && !document.hidden);
    function motion() {
      setReduced(media.matches);
      seek(media.matches ? 3 : 0, !media.matches);
    }
    const observer = inView ? null : new IntersectionObserver(([entry]) => {
      inView = entry.isIntersecting;
      update();
    });
    observer?.observe(element);
    document.addEventListener("visibilitychange", update);
    media.addEventListener("change", motion);
    update();
    motion();
    return () => {
      observer?.disconnect();
      document.removeEventListener("visibilitychange", update);
      media.removeEventListener("change", motion);
    };
  }, []);

  useEffect(() => {
    if (!playing) return;
    let frame: number;
    let last: number | undefined;
    function tick(now: number) {
      elapsed.current = Math.min(END, elapsed.current + Math.min(now - (last ?? now), 80));
      last = now;
      const time = elapsed.current;
      if (progress.current) progress.current.style.transform = `scaleX(${time / END})`;
      if (step + 1 < STARTS.length && time >= STARTS[step + 1]) setStep(step + 1);
      if (time < END) frame = requestAnimationFrame(tick);
      else setRunning(false);
    }
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing, step]);

  function toggle() {
    if (reduced) seek((step + 1) % STARTS.length);
    else if (elapsed.current === END) seek(0, true);
    else setRunning(!running);
  }

  return { panel, progress, step, running, playing, reduced, seek, toggle };
}
