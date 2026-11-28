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
type Filters = { system: string; kind: string; rated: string; year_min: string; rating_min: string };
const NONE: Filters = { system: "", kind: "", rated: "", year_min: "", rating_min: "" };

const KINDS = [["game", "Games"], ["console", "Consoles"], ["accessory", "Accessories"]];
const YEARS = ["2020", "2015", "2010", "2000"];
const RATINGS = [["4", "4 stars and up"], ["4.5", "4.5 stars and up"]];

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

  const active = submitted !== "" || Object.values(filters).some(Boolean);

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

  const set = (key: keyof Filters) => (e: React.ChangeEvent<HTMLSelectElement>) =>
    setFilters({ ...filters, [key]: e.target.value });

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
        </form>

        <div className="filters" data-testid="filters">
          <label>Platform
            <select value={filters.system} onChange={set("system")} data-testid="filter-system">
              <option value="">Any</option>
              {current.length > 0 && (
                <optgroup label="Current">
                  {current.map((s) => <option key={s.system} value={s.system}>{s.system}</option>)}
                </optgroup>
              )}
              {older.length > 0 && (
                <optgroup label="Older systems">
                  {older.map((s) => <option key={s.system} value={s.system}>{s.system}</option>)}
                </optgroup>
              )}
            </select>
          </label>
          <label>Type
            <select value={filters.kind} onChange={set("kind")} data-testid="filter-kind">
              <option value="">Any</option>
              {KINDS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
            </select>
          </label>
          <label>Age rating
            <select value={filters.rated} onChange={set("rated")} data-testid="filter-rated">
              <option value="">Any</option>
              {facets?.rated.map((r) => <option key={r.rated} value={r.rated}>{r.rated}</option>)}
            </select>
          </label>
          <label>Released
            <select value={filters.year_min} onChange={set("year_min")} data-testid="filter-year">
              <option value="">Any time</option>
              {YEARS.map((y) => <option key={y} value={y}>{y} or later</option>)}
            </select>
          </label>
          <label>Rating
            <select value={filters.rating_min} onChange={set("rating_min")} data-testid="filter-rating">
              <option value="">Any</option>
              {RATINGS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
            </select>
          </label>
          {active && (
            <button type="button" className="link" data-testid="filters-clear"
                    onClick={() => { setFilters(NONE); setQ(""); setSubmitted(""); }}>
              Clear
            </button>
          )}
        </div>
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
