"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { Cover, ItemList, Stars, Status } from "@/components/ItemList";
import { api, ApiError, type Item, type ItemPage as Product } from "@/lib/api";
import { useAuth } from "@/lib/auth";

export default function ItemPage() {
  const id = decodeURIComponent(useParams<{ id: string }>().id);
  const { ready, signedIn } = useAuth();
  const [item, setItem] = useState<Product | null>(null);
  const [more, setMore] = useState(false);
  const [similar, setSimilar] = useState<Item[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<boolean | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setItem(null);
    setError(null);
    api<Product>(`/items/${encodeURIComponent(id)}`)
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
        <p className="rating-line"><Stars item={item} long /></p>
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
        <Facts item={item} />
        <p className="small">
          <a href={`https://www.amazon.com/dp/${encodeURIComponent(item.item_id)}`} rel="noopener noreferrer"
             target="_blank">View on Amazon</a>
        </p>
        </div>
      </section>
      {(item.description || item.features.length > 0) && (
        <section className="about" data-testid="about">
          <h2>About this product</h2>
          {item.features.length > 0 && (
            <ul className="features">{item.features.map((f, i) => <li key={i}>{f}</li>)}</ul>
          )}
          {item.description && (
            <>
              <p className={more ? "description" : "description clamped"}>{item.description}</p>
              {item.description.length > 400 && (
                <button className="link" onClick={() => setMore(!more)} aria-expanded={more}>
                  {more ? "Show less" : "Show more"}
                </button>
              )}
            </>
          )}
          <p className="muted small">Text from the product listing (Amazon Reviews 2023 metadata).</p>
        </section>
      )}
      <section>
        <h2>You may also like</h2>
        <p className="muted small">Based on what other people who reviewed this product also reviewed.</p>
        <Status loading={similar === null} empty={similar?.length === 0 ? "No similar products yet." : null} />
        {similar && similar.length > 0 && <ItemList items={similar} testId="similar" />}
      </section>
    </>
  );
}

const fmtDate = (iso: string) =>
  new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-US", { year: "numeric", month: "long", day: "numeric", timeZone: "UTC" });

// Games show release date, rating and publisher; hardware shows the manufacturer.
// Review numbers come from the reviews this site's models use, not from Amazon's star rating.
function Facts({ item }: { item: Product }) {
  const game = item.kind === "game";
  const rows: [string, string][] = [];
  if (item.release_date)
    rows.push([item.date_source === "release" ? "Released" : "First listed on Amazon", fmtDate(item.release_date)]);
  if (game && item.rated) rows.push(["ESRB rating", item.rated]);
  if (item.publisher) rows.push([game ? "Publisher" : "Brand", item.publisher]);
  if (!game && item.manufacturer && item.manufacturer !== item.publisher) rows.push(["Manufacturer", item.manufacturer]);
  if (item.reviews) {
    const span = item.first_review && item.last_review
      ? `, ${new Date(`${item.first_review}T00:00:00Z`).getUTCFullYear()} to ${new Date(`${item.last_review}T00:00:00Z`).getUTCFullYear()}`
      : "";
    rows.push(["Reviews in this data",
      `${item.reviews.toLocaleString("en-US")}, average ${item.mean_rating?.toFixed(1)} of 5${span}`]);
  }
  if (rows.length === 0) return null;
  return (
    <dl className="facts" data-testid="facts">
      {rows.map(([k, v]) => (
        <div key={k}><dt>{k}</dt><dd>{v}</dd></div>
      ))}
    </dl>
  );
}
