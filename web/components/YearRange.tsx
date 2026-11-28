"use client";

import { useRef } from "react";

// Two-handle year range drawn as in the mockup: a 2px hairline, the chosen span in accent,
// and 2x14px tick handles centred on the line. Drag, click the line, or use the arrow keys.
export function YearRange({ min, max, lo, hi, onChange }: {
  min: number; max: number; lo: number; hi: number; onChange: (lo: number, hi: number) => void;
}) {
  const track = useRef<HTMLDivElement>(null);
  const pct = (y: number) => `${((y - min) / (max - min)) * 100}%`;
  const yearAt = (clientX: number) => {
    const r = track.current!.getBoundingClientRect();
    const f = Math.min(1, Math.max(0, (clientX - r.left) / r.width));
    return Math.round(min + f * (max - min));
  };
  const set = (which: "lo" | "hi", y: number) =>
    which === "lo" ? onChange(Math.min(y, hi), hi) : onChange(lo, Math.max(y, lo));

  const drag = (which: "lo" | "hi") => (e: React.PointerEvent) => {
    e.preventDefault();
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
    const move = (ev: PointerEvent) => set(which, yearAt(ev.clientX));
    const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };
  const key = (which: "lo" | "hi") => (e: React.KeyboardEvent) => {
    const v = which === "lo" ? lo : hi;
    const step = e.key === "ArrowRight" || e.key === "ArrowUp" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowDown" ? -1 : 0;
    if (step) { e.preventDefault(); set(which, Math.min(max, Math.max(min, v + step))); }
  };
  const clickTrack = (e: React.PointerEvent) => {
    if (e.target !== e.currentTarget) return;
    const y = yearAt(e.clientX);
    set(Math.abs(y - lo) <= Math.abs(y - hi) ? "lo" : "hi", y);
  };

  return (
    <div className="yr" data-testid="filter-year">
      <div className="yr-track" ref={track} onPointerDown={clickTrack}>
        <div className="yr-fill" style={{ left: pct(lo), width: `calc(${pct(hi)} - ${pct(lo)})` }} />
        {(["lo", "hi"] as const).map((w) => (
          <div key={w} className="yr-tick" style={{ left: pct(w === "lo" ? lo : hi) }}
               role="slider" tabIndex={0} aria-label={w === "lo" ? "Released from" : "Released to"}
               aria-valuemin={min} aria-valuemax={max} aria-valuenow={w === "lo" ? lo : hi}
               onPointerDown={drag(w)} onKeyDown={key(w)} data-testid={`filter-year-${w === "lo" ? "min" : "max"}`} />
        ))}
      </div>
      <div className="yr-axis"><span>{min}</span><span>{max}</span></div>
    </div>
  );
}
