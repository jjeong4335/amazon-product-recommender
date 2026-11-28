import Link from "next/link";
import { itemPath, type Item } from "@/lib/api";

// Box art from Amazon's CDN when the product has an image; otherwise a plain tile
// with the platform, so a missing image never leaves a broken-image icon.
export function Cover({ item, size = "shelf" }: { item: Item; size?: "shelf" | "hero" }) {
  return (
    <div className={`cover cover-${size}`}>
      {item.image_url ? (
        <img src={item.image_url} alt="" loading="lazy" referrerPolicy="no-referrer" />
      ) : (
        <span className="cover-blank">{item.platform ?? "Game"}</span>
      )}
    </div>
  );
}

// Amazon star rating as of 2023: "★ 4.3 (1,234)". Display only; the models never see it.
export function Stars({ item, long = false }: { item: Item; long?: boolean }) {
  if (item.rating == null || !item.rating_count) return null;
  const count = item.rating_count.toLocaleString("en-US");
  return (
    <span className="stars" data-testid="stars"
          aria-label={`Rated ${item.rating.toFixed(1)} out of 5 by ${count} Amazon shoppers`}>
      <span aria-hidden>★</span> {item.rating.toFixed(1)}{" "}
      <span className="stars-count">{long ? `from ${count} ratings on Amazon (2023)` : `(${count})`}</span>
    </span>
  );
}

export function ItemList({ items, testId, action, ranked = true }: {
  items: Item[];
  testId?: string;
  action?: (item: Item) => React.ReactNode;
  ranked?: boolean;
}) {
  return (
    <ol className="shelf" data-testid={testId}>
      {items.map((it, i) => (
        <li key={it.item_id} className="slot" data-testid="item-card">
          <Link href={itemPath(it.item_id)} className="slot-link">
            <Cover item={it} />
            {ranked && <span className="slot-rank" aria-label={`rank ${it.rank ?? i + 1}`}>{it.rank ?? i + 1}</span>}
            <span className="item-title">{it.title || "Untitled product"}</span>
          </Link>
          <Stars item={it} />
          {it.platform && <span className="slot-meta">{it.platform}</span>}
          {it.because?.title && (
            <span className="slot-because" data-testid="because">Because you saved {it.because.title}</span>
          )}
          {action?.(it)}
        </li>
      ))}
    </ol>
  );
}

export function Status({ loading, error, empty }: { loading?: boolean; error?: string | null; empty?: string | null }) {
  if (loading) return <p className="muted">Loading…</p>;
  if (error) return <p className="error" role="alert">{error}</p>;
  if (empty) return <p className="muted" data-testid="empty">{empty}</p>;
  return null;
}
