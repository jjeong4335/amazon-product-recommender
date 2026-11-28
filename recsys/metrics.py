"""Top-K ranking metrics with binary relevance."""
import math


def precision_at_k(recs: list, relevant: set, k: int) -> float:
    return sum(1 for i in recs[:k] if i in relevant) / k


def recall_at_k(recs: list, relevant: set, k: int) -> float:
    return sum(1 for i in recs[:k] if i in relevant) / len(relevant) if relevant else 0.0


def ndcg_at_k(recs: list, relevant: set, k: int) -> float:
    dcg = sum(1 / math.log2(rank + 2) for rank, i in enumerate(recs[:k]) if i in relevant)
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def hit_rate_at_k(recs: list, relevant: set, k: int) -> float:
    return float(any(i in relevant for i in recs[:k]))


def evaluate(all_recs: dict, relevant: dict, k: int, n_items: int) -> dict:
    """Mean of each metric over users that have relevant items, plus catalog coverage
    (share of the catalog that appears in anyone's top K: low = only blockbusters)."""
    users = [u for u in relevant if u in all_recs]
    if not users:
        return {"users": 0}
    m = {
        f"precision@{k}": sum(precision_at_k(all_recs[u], relevant[u], k) for u in users) / len(users),
        f"recall@{k}": sum(recall_at_k(all_recs[u], relevant[u], k) for u in users) / len(users),
        f"ndcg@{k}": sum(ndcg_at_k(all_recs[u], relevant[u], k) for u in users) / len(users),
        f"hit_rate@{k}": sum(hit_rate_at_k(all_recs[u], relevant[u], k) for u in users) / len(users),
        "coverage": len({i for u in users for i in all_recs[u][:k]}) / n_items,
        "users": len(users),
    }
    return m
