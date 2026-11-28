"use client";

import { useEffect, useState } from "react";
import { ItemList, Status } from "@/components/ItemList";
import { Trending } from "@/components/Trending";
import { api, sourceLabel, type Item, type RecList, type SearchMode } from "@/lib/api";
import { useAuth } from "@/lib/auth";

const MODES: { value: SearchMode; label: string }[] = [
  { value: "semantic", label: "By meaning" },
  { value: "keyword", label: "Exact words" },
  { value: "hybrid", label: "Both" },
];

export default function SearchPage() {
  const { ready, signedIn } = useAuth();
  const [q, setQ] = useState("");
  const [mode, setMode] = useState<SearchMode>("semantic");
  const [results, setResults] = useState<Item[] | null>(null);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [recs, setRecs] = useState<RecList | null>(null);
  const [recsError, setRecsError] = useState<string | null>(null);

  useEffect(() => {
    if (!ready) return;
    setRecs(null);
    if (!signedIn) return;
    api<RecList>("/me/recommendations?k=10")
      .then(setRecs)
      .catch((e) => setRecsError(e.message));
  }, [ready, signedIn]);

  async function search(e: React.FormEvent) {
    e.preventDefault();
    if (!q.trim()) return;
    setSearching(true);
    setSearchError(null);
    try {
      const r = await api<{ items: Item[] }>(
        `/search?${new URLSearchParams({ q: q.trim(), mode, k: "10" })}`,
      );
      setResults(r.items);
    } catch (err) {
      setSearchError((err as Error).message);
      setResults(null);
    } finally {
      setSearching(false);
    }
  }

  return (
    <>
      <section className="hero">
        <h1>Find a game</h1>
        <p className="muted">Search 25,000 video game products by meaning, not just by the words in the title.</p>
        <form onSubmit={search} className="search" role="search">
          <input
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder='Try "racing wheel for xbox" or "cozy farming game"'
            aria-label="Search"
            maxLength={200}
            data-testid="search-input"
          />
          <button type="submit" disabled={searching} data-testid="search-submit">Search</button>
        </form>
        <div className="modes" role="radiogroup" aria-label="Search mode">
          {MODES.map((m) => (
            <label key={m.value} className={mode === m.value ? "mode on" : "mode"}>
              <input type="radio" name="mode" value={m.value} checked={mode === m.value}
                     onChange={() => setMode(m.value)} data-testid={`mode-${m.value}`} />
              {m.label}
            </label>
          ))}
        </div>
      </section>

      {(results || searching || searchError) && (
        <section>
          <h2>Results</h2>
          <Status loading={searching} error={searchError}
                  empty={results && results.length === 0 ? "No results. Try searching by meaning." : null} />
          {results && results.length > 0 && <ItemList items={results} testId="search-results" />}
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
