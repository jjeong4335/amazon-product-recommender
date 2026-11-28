import Link from "next/link";
import { itemPath, type Item } from "@/lib/api";

export function ItemList({ items, testId, action }: {
  items: Item[];
  testId?: string;
  action?: (item: Item) => React.ReactNode;
}) {
  return (
    <ol className="items" data-testid={testId}>
      {items.map((it, i) => (
        <li key={it.item_id} className="item" data-testid="item-card">
          <span className="rank">{it.rank ?? i + 1}</span>
          <div className="item-body">
            <Link href={itemPath(it.item_id)} className="item-title">
              {it.title || <em>Untitled product</em>}
            </Link>
            {it.platform && <span className="tag">{it.platform}</span>}
          </div>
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
