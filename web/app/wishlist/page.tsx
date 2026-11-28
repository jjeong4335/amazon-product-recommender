"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { ItemList, Status } from "@/components/ItemList";
import { Trending } from "@/components/Trending";
import { api, sourceLabel, type Item, type RecList } from "@/lib/api";
import { useAuth } from "@/lib/auth";

export default function WishlistPage() {
  const { ready, signedIn } = useAuth();
  const router = useRouter();
  const [items, setItems] = useState<Item[] | null>(null);
  const [recs, setRecs] = useState<RecList | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    api<{ items: Item[] }>("/me/wishlist").then((r) => setItems(r.items)).catch((e) => setError(e.message));
    api<RecList>("/me/recommendations?k=10").then(setRecs).catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    if (!ready) return;
    if (!signedIn) router.replace("/login?next=/wishlist");
    else load();
  }, [ready, signedIn, router, load]);

  async function remove(id: string) {
    try {
      const r = await api<{ items: Item[] }>(`/me/wishlist/${encodeURIComponent(id)}`, { method: "DELETE" });
      setItems(r.items);
      setRecs(await api<RecList>("/me/recommendations?k=10"));
    } catch (e) {
      setError((e as Error).message);
    }
  }

  if (!ready || !signedIn) return <Status loading />;

  return (
    <>
      <section>
        <h1>Your wishlist</h1>
        <Status error={error} loading={items === null && !error}
                empty={items?.length === 0 ? "Nothing saved yet. Open a game and add it to your wishlist." : null} />
        {items && items.length > 0 && (
          <ItemList items={items} testId="wishlist"
                    action={(it) => (
                      <button className="link" onClick={() => remove(it.item_id)} data-testid="wishlist-remove">
                        Remove
                      </button>
                    )} />
        )}
      </section>
      {recs?.source === "fallback_cold_start" ? (
        <Trending note="Your wishlist is empty, so these are the most reviewed products right now." />
      ) : (
        <section>
          <h2 data-testid="recs-heading">{recs ? sourceLabel[recs.source] : "Recommendations"}</h2>
          {recs && (
            <p className="muted small">
              {recs.wishlist_size === 1
                ? "Picked for the game in your wishlist, from what other people who reviewed it also reviewed."
                : `Picked for the ${recs.wishlist_size} games in your wishlist, from what other people who reviewed them also reviewed.`}
            </p>
          )}
          {recs && <ItemList items={recs.items} testId="recs" />}
          <p className="muted small"><Link href="/search">Back to search</Link></p>
        </section>
      )}
    </>
  );
}
