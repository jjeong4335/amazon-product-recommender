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
};
type Filters = { system: string; kind: string; rated_max: string; year_min: string; rating_min: string };
const NONE: Filters = { system: "", kind: "", rated_max: "", year_min: "", rating_min: "" };

const KINDS = [["game", "Games"], ["console", "Consoles"], ["accessory", "Accessories"]];
// sliders: the leftmost (or rightmost, for age) position means "any"
const AGES = ["Early Childhood", "Everyone", "Everyone 10+", "Teen", "Mature", "Adults Only"];
const YEAR_FROM = 1990, YEAR_TO = 2023;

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

  const toggle = (key: keyof Filters, v: string) => setFilters({ ...filters, [key]: filters[key] === v ? "" : v });
  const chips: [keyof Filters, string][] = [
    ["system", filters.system],
    ["kind", KINDS.find(([v]) => v === filters.kind)?.[1] ?? ""],
    ["rated_max", filters.rated_max && `Up to ${filters.rated_max}`],
    ["year_min", filters.year_min && `${filters.year_min} or later`],
    ["rating_min", filters.rating_min && `★ ${filters.rating_min}+`],
  ].filter(([, l]) => l) as [keyof Filters, string][];

  const current = facets?.systems.filter((s) => !s.older) ?? [];
  const older = facets?.systems.filter((s) => s.older) ?? [];

  return (
    <>
      <section className="hero">
        <h1>Find a game</h1>
        <p className="muted">Describe what you&apos;re looking for. Search matches meaning, not only the words in the title.</p>
        <form onSubmit={(e) => { e.preventDefault(); setSubmitted(q.trim()); }} className="search" role="search">
          <input value={q} onChange={(e) => setQ(e.target.value)} maxLength={200} aria-label="Search"
                 placeholder='Try "racing wheel for xbox" or "cozy farming game"' data-testid="search-input" />
          <button type="submit" disabled={loading} data-testid="search-submit">Search</button>
          <button type="button" className="secondary" aria-expanded={open} aria-controls="filter-panel"
                  onClick={() => setOpen(!open)} data-testid="filters-toggle">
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
                {current.map((x) => (
                  <Pill key={x.system} on={filters.system === x.system} testId={`system-${x.system}`}
                        onClick={() => toggle("system", x.system)}>{x.system}</Pill>
                ))}
                {older.length > 0 && (
                  <select className="pill-select" value={older.some((x) => x.system === filters.system) ? filters.system : ""}
                          onChange={(e) => setFilters({ ...filters, system: e.target.value })} aria-label="Older systems">
                    <option value="">Older systems</option>
                    {older.map((x) => <option key={x.system} value={x.system}>{x.system}</option>)}
                  </select>
                )}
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
            <label className="range">
              <span className="filter-label">Age rating up to: <strong>{filters.rated_max || "any"}</strong></span>
              <input type="range" min={0} max={AGES.length} step={1} data-testid="filter-age"
                     value={filters.rated_max ? AGES.indexOf(filters.rated_max) : AGES.length}
                     onChange={(e) => { const i = +e.target.value; setFilters({ ...filters, rated_max: i >= AGES.length ? "" : AGES[i] }); }} />
            </label>
            <label className="range">
              <span className="filter-label">Released: <strong>{filters.year_min ? `${filters.year_min} or later` : "any time"}</strong></span>
              <input type="range" min={YEAR_FROM - 1} max={YEAR_TO} step={1} data-testid="filter-year"
                     value={filters.year_min || YEAR_FROM - 1}
                     onChange={(e) => { const y = +e.target.value; setFilters({ ...filters, year_min: y < YEAR_FROM ? "" : String(y) }); }} />
            </label>
            <div>
              <p className="filter-label">Rating</p>
              <div className="pills">
                {[["4", "★ 4+"], ["4.5", "★ 4.5+"]].map(([v, l]) => (
                  <Pill key={v} on={filters.rating_min === v} testId={`rating-${v}`} onClick={() => toggle("rating_min", v)}>{l}</Pill>
                ))}
              </div>
            </div>
          </div>
        )}
      </section>

      {active ? (
        <section>
          <h2>{submitted ? `Results for “${submitted}”` : "Most reviewed matches"}</h2>
          <Status loading={loading && !results} error={error}
                  empty={results && results.length === 0 ? "Nothing matches these filters. Remove one to see more." : null} />
          {results && results.length > 0 && <ItemList items={results} testId="search-results" ranked={false} />}
        </section>
      ) : ready && (!signedIn || recs?.source === "fallback_cold_start") ? (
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
