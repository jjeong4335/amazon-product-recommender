"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { Cover, ItemList, Status } from "@/components/ItemList";
import { api, ApiError, type Item } from "@/lib/api";
import { useAuth } from "@/lib/auth";

export default function ItemPage() {
  const id = decodeURIComponent(useParams<{ id: string }>().id);
  const { ready, signedIn } = useAuth();
  const [item, setItem] = useState<Item | null>(null);
  const [similar, setSimilar] = useState<Item[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<boolean | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setItem(null);
    setError(null);
    api<Item>(`/items/${encodeURIComponent(id)}`)
      .then(setItem)
      .catch((e) => setError(e instanceof ApiError && e.status === 404 ? "This product doesn't exist." : e.message));
    api<{ items: Item[] }>(`/similar/${encodeURIComponent(id)}?k=8`)
      .then((r) => setSimilar(r.items))
      .catch(() => setSimilar([]));
  }, [id]);

  useEffect(() => {
    if (!ready || !signedIn) return setSaved(null);
    api<{ items: Item[] }>("/me/wishlist")
      .then((r) => setSaved(r.items.some((x) => x.item_id === id)))
      .catch(() => setSaved(null));
  }, [ready, signedIn, id]);

  async function toggle() {
    setBusy(true);
    try {
      await api(`/me/wishlist/${encodeURIComponent(id)}`, { method: saved ? "DELETE" : "PUT" });
      setSaved(!saved);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  if (error && !item) return <Status error={error} />;
  if (!item) return <Status loading />;

  return (
    <>
      <section className="detail">
        <Cover item={item} size="hero" />
        <div className="detail-text">
        <p className="crumbs"><Link href="/search">Search</Link> / {item.platform ?? item.main_category ?? "Product"}</p>
        <h1 data-testid="item-title">{item.title || "Untitled product"}</h1>
        <p className="muted">
          {[item.platform, item.price != null ? `$${item.price.toFixed(2)}` : null].filter(Boolean).join(", ")}
        </p>
        {signedIn ? (
          <button onClick={toggle} disabled={busy || saved === null} className={saved ? "secondary" : ""}
                  data-testid="wishlist-toggle">
            {saved ? "✓ In your wishlist" : "Add to wishlist"}
          </button>
        ) : (
          ready && <Link href={`/login?next=${encodeURIComponent(`/item/${encodeURIComponent(id)}`)}`} className="button">Sign in to save</Link>
        )}
        {error && <Status error={error} />}
        </div>
      </section>
      <section>
        <h2>You may also like</h2>
        <p className="muted small">Based on what other people who reviewed this product also reviewed.</p>
        <Status loading={similar === null} empty={similar?.length === 0 ? "No similar products yet." : null} />
        {similar && similar.length > 0 && <ItemList items={similar} testId="similar" />}
      </section>
    </>
  );
}
