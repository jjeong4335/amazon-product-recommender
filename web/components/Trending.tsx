"use client";

import { useEffect, useState } from "react";
import { ItemList, Status } from "@/components/ItemList";
import { api, type RecList } from "@/lib/api";

// Most reviewed in the last 180 days, within one product group. Amazon's video game
// category is mostly hardware: unfiltered, 83 of the top 100 are accessories.
const TABS = [
  { kind: "game", label: "Games" },
  { kind: "hardware", label: "Consoles & accessories" },
] as const;
type Kind = (typeof TABS)[number]["kind"];

export function Trending({ note }: { note?: string }) {
  const [kind, setKind] = useState<Kind>("game");
  const [list, setList] = useState<RecList | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setList(null);
    setError(null);
    api<RecList>(`/popular?k=10&kind=${kind}`).then(setList).catch((e) => setError(e.message));
  }, [kind]);

  return (
    <section>
      <h2 data-testid="recs-heading">Trending now</h2>
      {note && <p className="muted">{note}</p>}
      <div className="tabs" role="tablist" aria-label="Product group">
        {TABS.map((t) => (
          <button key={t.kind} role="tab" aria-selected={kind === t.kind}
                  className={kind === t.kind ? "tab on" : "tab"} onClick={() => setKind(t.kind)}
                  data-testid={`tab-${t.kind}`}>
            {t.label}
          </button>
        ))}
      </div>
      <Status loading={!list && !error} error={error} />
      {list && <ItemList items={list.items} testId="recs" />}
    </section>
  );
}
