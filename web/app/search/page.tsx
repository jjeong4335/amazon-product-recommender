"use client";

import { useEffect, useState } from "react";
import { ItemList, Status } from "@/components/ItemList";
import { Trending } from "@/components/Trending";
import { api, sourceLabel, type Item, type RecList } from "@/lib/api";
import { useAuth } from "@/lib/auth";

// Search is by meaning (it measured best; see the home page). Filters narrow it down, and work
// without a query too: then the most reviewed products that match come first.

type Facets = {
  systems: { system: string; older: boolean; n: number }[];
  rated: { rated: string; n: number }[];
  years?: { year: number; n: number }[];
};
type Filters = { family: string; kind: string; rated_max: string; year_min: string; year_max: string; rating_min: string };
const NONE: Filters = { family: "", kind: "", rated_max: "", year_min: "", year_max: "", rating_min: "" };
const FAMILIES = [["playstation", "PlayStation"], ["xbox", "Xbox"], ["nintendo", "Nintendo"], ["pc", "PC"], ["etc", "Etc"]];

const KINDS = [["game", "Games"], ["console", "Consoles"], ["accessory", "Accessories"]];
// sliders: the leftmost (or rightmost, for age) position means "any"
const AGES = ["Early Childhood", "Everyone", "Everyone 10+", "Teen", "Mature", "Adults Only"];
const AGE_SEGMENTS = [["Everyone", "E"], ["Everyone 10+", "E10+"], ["Teen", "T"], ["Mature", "M"], ["", "Any"]];
const YEAR_FROM = 1990, YEAR_TO = 2023; // released-year slider bounds

export default function SearchPage() {
  const { ready, signedIn } = useAuth();
  const [q, setQ] = useState("");
  const [submitted, setSubmitted] = useState("");
  const [filters, setFilters] = useState<Filters>(NONE);
  const [facets, setFacets] = useState<Facets | null>(null);
  const [results, setResults] = useState<Item[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [recs, setRecs] = useState<RecList | null>(null);
  const [recsError, setRecsError] = useState<string | null>(null);

  const [open, setOpen] = useState(false);
  const nActive = Object.values(filters).filter(Boolean).length;
  const active = submitted !== "" || nActive > 0;

  useEffect(() => {
    api<Facets>("/facets").then(setFacets).catch(() => setFacets({ systems: [], rated: [] }));
  }, []);

  useEffect(() => {
    if (!ready) return;
    setRecs(null);
    if (!signedIn) return;
    api<RecList>("/me/recommendations?k=10").then(setRecs).catch((e) => setRecsError(e.message));
  }, [ready, signedIn]);

  useEffect(() => {
    if (!active) {
      setResults(null);
      return;
    }
    const params = new URLSearchParams({ k: "24" });
    if (submitted) params.set("q", submitted);
    for (const [key, value] of Object.entries(filters)) if (value) params.set(key, value);
    let current = true;
    setLoading(true);
    setError(null);
    api<{ items: Item[] }>(`/browse?${params}`)
      .then((r) => current && setResults(r.items))
      .catch((e) => current && setError(e.message))
      .finally(() => current && setLoading(false));
    return () => {
      current = false;
    };
  }, [submitted, filters, active]);

  const lo = filters.year_min ? +filters.year_min : YEAR_FROM;
  const hi = filters.year_max ? +filters.year_max : YEAR_TO;
  const yearLabel = !filters.year_min && !filters.year_max ? "any time"
    : `${filters.year_min || YEAR_FROM} to ${filters.year_max || YEAR_TO}`;
  const maxYear = Math.max(1, ...(facets?.years ?? []).map((r) => r.n));
  const setYear = (side: "min" | "max", raw: number) => {
    if (!Number.isFinite(raw)) return;
    const v = Math.min(YEAR_TO, Math.max(YEAR_FROM, raw));
    if (side === "min") { const x = Math.min(v, hi); setFilters({ ...filters, year_min: x <= YEAR_FROM ? "" : String(x) }); }
    else { const x = Math.max(v, lo); setFilters({ ...filters, year_max: x >= YEAR_TO ? "" : String(x) }); }
  };
  const toggle = (key: keyof Filters, v: string) => setFilters({ ...filters, [key]: filters[key] === v ? "" : v });
  const chips: [keyof Filters, string][] = [
    ["family", FAMILIES.find(([v]) => v === filters.family)?.[1] ?? ""],
    ["kind", KINDS.find(([v]) => v === filters.kind)?.[1] ?? ""],
    ["rated_max", filters.rated_max && `Up to ${filters.rated_max}`],
    ["year_min", filters.year_min && `From ${filters.year_min}`],
    ["year_max", filters.year_max && `Until ${filters.year_max}`],
    ["rating_min", filters.rating_min && `★ ${filters.rating_min}+`],
  ].filter(([, l]) => l) as [keyof Filters, string][];


  return (
    <>
      <section className="hero">
        <h1>Find a game</h1>
        <p className="muted">Describe what you&apos;re looking for. Search matches meaning, not only the words in the title.</p>
        <form onSubmit={(e) => { e.preventDefault(); setSubmitted(q.trim()); }} className="search" role="search">
          <input value={q} onChange={(e) => setQ(e.target.value)} maxLength={200} aria-label="Search"
                 placeholder='Try "racing wheel for xbox" or "cozy farming game"' data-testid="search-input" />
          <button type="submit" disabled={loading} data-testid="search-submit">Search</button>
          <button type="button" className="secondary filters-btn" aria-expanded={open} aria-controls="filter-panel"
                  onClick={() => setOpen(!open)} data-testid="filters-toggle">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden>
              <path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0" /><circle cx="16" cy="6" r="2" /><circle cx="10" cy="12" r="2" /><circle cx="18" cy="18" r="2" />
            </svg>
            Filters{nActive > 0 ? ` · ${nActive}` : ""}
          </button>
        </form>

        {nActive > 0 && (
          <div className="chips" data-testid="active-filters">
            {chips.map(([key, label]) => (
              <button key={key} type="button" className="chip on" onClick={() => setFilters({ ...filters, [key]: "" })}
                      aria-label={`Remove filter ${label}`}>
                {label} <span aria-hidden>×</span>
              </button>
            ))}
            <button type="button" className="link" data-testid="filters-clear"
                    onClick={() => { setFilters(NONE); setQ(""); setSubmitted(""); }}>Clear all</button>
          </div>
        )}
        {open && (
          <div className="filters" id="filter-panel" data-testid="filters">
            <div>
              <p className="filter-label">Platform</p>
              <div className="pills">
                {FAMILIES.map(([v, l]) => (
                  <Pill key={v} on={filters.family === v} testId={`family-${v}`} onClick={() => toggle("family", v)}>{l}</Pill>
                ))}
              </div>
            </div>
            <div>
              <p className="filter-label">Type</p>
              <div className="pills">
                {KINDS.map(([v, l]) => (
                  <Pill key={v} on={filters.kind === v} testId={`kind-${v}`} onClick={() => toggle("kind", v)}>{l}</Pill>
                ))}
              </div>
            </div>
            <div>
              <p className="filter-label">Age rating up to: <strong>{filters.rated_max || "any"}</strong></p>
              <div className="seg" role="radiogroup" aria-label="Age rating up to" data-testid="filter-age">
                {AGE_SEGMENTS.map(([v, l]) => {
                  const on = v === "" ? !filters.rated_max
                    : !!filters.rated_max && AGES.indexOf(v) <= AGES.indexOf(filters.rated_max);
                  return (
                    <button key={l} type="button" role="radio" aria-checked={filters.rated_max === v}
                            className={on ? "on" : ""} data-testid={`age-${l}`}
                            onClick={() => setFilters({ ...filters, rated_max: v })}>{l}</button>
                  );
                })}
              </div>
            </div>
            <div className="range">
              <span className="filter-label">Released: <strong>{yearLabel}</strong></span>
              <div className="hist" aria-hidden>
                {Array.from({ length: YEAR_TO - YEAR_FROM + 1 }, (_, i) => YEAR_FROM + i).map((y) => {
                  const n = facets?.years?.find((r) => r.year === y)?.n ?? 0;
                  return <i key={y} className={y >= lo && y <= hi ? "in" : ""} style={{ height: `${(n / maxYear) * 100}%` }} />;
                })}
              </div>
              <div className="dual" data-testid="filter-year"
                   style={{ ["--lo" as string]: `${((lo - YEAR_FROM) / (YEAR_TO - YEAR_FROM)) * 100}%`,
                            ["--hi" as string]: `${((hi - YEAR_FROM) / (YEAR_TO - YEAR_FROM)) * 100}%` }}>
                <input type="range" min={YEAR_FROM} max={YEAR_TO} step={1} aria-label="Released from" value={lo}
                       data-testid="filter-year-min" onChange={(e) => setYear("min", +e.target.value)} />
                <input type="range" min={YEAR_FROM} max={YEAR_TO} step={1} aria-label="Released to" value={hi}
                       data-testid="filter-year-max" onChange={(e) => setYear("max", +e.target.value)} />
              </div>
              <div className="years">
                <label>From <input type="number" min={YEAR_FROM} max={YEAR_TO} value={lo}
                                   onChange={(e) => setYear("min", +e.target.value)} /></label>
                <label>To <input type="number" min={YEAR_FROM} max={YEAR_TO} value={hi}
                                 onChange={(e) => setYear("max", +e.target.value)} /></label>
              </div>
            </div>
            <div>
              <p className="filter-label">Rating</p>
              <div className="pills">
                {[["", "Any"], ["4", "★ 4+"], ["4.5", "★ 4.5+"]].map(([v, l]) => (
                  <Pill key={v || "any"} on={filters.rating_min === v} testId={`rating-${v || "any"}`}
                        onClick={() => setFilters({ ...filters, rating_min: v })}>{l}</Pill>
                ))}
              </div>
            </div>
          </div>
        )}
      </section>

      {active && (
        <section>
          <h2>{submitted ? `Results for “${submitted}”` : "Most reviewed matches"}</h2>
          <Status loading={loading && !results} error={error}
                  empty={results && results.length === 0 ? "Nothing matches these filters. Remove one to see more." : null} />
          {results && results.length > 0 && <ItemList items={results} testId="search-results" ranked={false} />}
        </section>
      )}

      {ready && (!signedIn || recs?.source === "fallback_cold_start") ? (
        <Trending note={signedIn ? "Add games to your wishlist and you get your own list here." : undefined} />
      ) : (
        <section>
          <h2 data-testid="recs-heading">{recs ? sourceLabel[recs.source] : "Picked for you"}</h2>
          <Status loading={!recs && !recsError} error={recsError} />
          {recs && <ItemList items={recs.items} testId="recs" />}
        </section>
      )}
    </>
  );
}

function Pill({ on, onClick, testId, children }: { on: boolean; onClick: () => void; testId: string; children: React.ReactNode }) {
  return (
    <button type="button" className={on ? "pill on" : "pill"} aria-pressed={on} onClick={onClick} data-testid={testId}>
      {children}
    </button>
  );
}
