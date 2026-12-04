"""SASRec: self-attentive sequential recommendation (Kang & McAuley, 2018), in PyTorch.

Each user is the time-ordered sequence of items they reviewed. A causal
transformer reads the last `max_len` items, and the output at each position is
trained to score the next item above one random item (binary cross-entropy on
the positive and the sampled negative, as in the paper). To recommend, the
output at the last position is compared with every item embedding (dot product).

Early stopping does not touch valid or test: before training, the last item of
up to `monitor_users` users is held out of the training sequences, and NDCG@10
on predicting that item (full ranking, seen items removed) is checked after every
epoch. The weights of the best epoch are kept. Recommendations then use each
user's whole training sequence, held-out item included.
"""
import numpy as np

from recsys.models.base import Recommender


def _ndcg_at_10(scores: np.ndarray, target: np.ndarray) -> float:
    """scores: (n, n_items) with seen items already -inf; target: (n,) item index."""
    t = scores[np.arange(len(target)), target][:, None]
    rank = (scores > t).sum(axis=1)                           # 0 = first
    return float(np.where(rank < 10, 1.0 / np.log2(rank + 2), 0.0).mean())


class SASRec(Recommender):
    name = "sasrec"

    def __init__(self, dim: int = 64, layers: int = 2, heads: int = 1, max_len: int = 50, dropout: float = 0.2,
                 lr: float = 1e-3, batch: int = 256, max_epochs: int = 30, patience: int = 3,
                 monitor_users: int = 2000, seed: int = 0, device: str | None = None, verbose: bool = False):
        self.dim, self.layers, self.heads, self.max_len, self.dropout = dim, layers, heads, max_len, dropout
        self.lr, self.batch, self.max_epochs, self.patience = lr, batch, max_epochs, patience
        self.monitor_users, self.seed, self.device, self.verbose = monitor_users, seed, device, verbose

    # ---- sequences -------------------------------------------------------------------
    def _sequences(self, train) -> list[np.ndarray]:
        """Per user row: item indices + 1 (0 is padding), oldest first."""
        t = train.sort_values(["timestamp", "itemId"], kind="stable")
        seqs = [np.zeros(0, dtype=np.int64)] * len(self.user_ids)
        for u, items in t.groupby("userId", sort=False)["itemId"]:
            seqs[self.uidx[u]] = np.array([self.iidx[i] + 1 for i in items], dtype=np.int64)
        return seqs

    def _pad(self, seqs: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(seqs), self.max_len), dtype=np.int64)
        for r, s in enumerate(seqs):
            s = s[-self.max_len:]
            if len(s):
                out[r, -len(s):] = s
        return out

    # ---- training ----------------------------------------------------------------------
    def _fit(self, train, items):
        import torch

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        dev = torch.device(self.device or "cpu")
        n = len(self.item_ids)
        self.seqs = self._sequences(train)

        long_enough = [r for r, s in enumerate(self.seqs) if len(s) >= 3]
        monitor = np.sort(rng.choice(long_enough, size=min(self.monitor_users, len(long_enough)), replace=False)) \
            if long_enough else np.zeros(0, dtype=np.int64)
        held = {int(r): int(self.seqs[r][-1]) for r in monitor}
        train_seqs = [s[:-1] if r in held else s for r, s in enumerate(self.seqs)]
        usable = [s for s in train_seqs if len(s) >= 2]
        inputs = self._pad([s[:-1] for s in usable])
        targets = self._pad([s[1:] for s in usable])
        user_sets = [set(s.tolist()) for s in usable]

        self.net = _Net(n + 1, self.dim, self.layers, self.heads, self.max_len, self.dropout).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, betas=(0.9, 0.98))
        bce = torch.nn.BCEWithLogitsLoss(reduction="none")
        best, best_state, since, self.history = -1.0, None, 0, []
        m_rows = np.array(sorted(held))
        m_target = np.array([held[r] - 1 for r in m_rows])
        m_seen = [train_seqs[r] - 1 for r in m_rows]
        for epoch in range(1, self.max_epochs + 1):
            self.net.train()
            order = rng.permutation(len(inputs))
            total, count = 0.0, 0
            for start in range(0, len(order), self.batch):
                idx = order[start:start + self.batch]
                x = torch.as_tensor(inputs[idx], device=dev)
                pos = torch.as_tensor(targets[idx], device=dev)
                neg_np = rng.integers(1, n + 1, size=targets[idx].shape)
                for j, b in enumerate(idx):                   # redraw negatives the user has reviewed
                    bad = np.isin(neg_np[j], list(user_sets[b]))
                    while bad.any():
                        neg_np[j, bad] = rng.integers(1, n + 1, size=int(bad.sum()))
                        bad = np.isin(neg_np[j], list(user_sets[b]))
                neg = torch.as_tensor(neg_np, device=dev)
                h = self.net(x)                                # (B, L, d)
                emb = self.net.item
                lp = (h * emb(pos)).sum(-1)
                ln = (h * emb(neg)).sum(-1)
                mask = (pos > 0).float()
                loss = ((bce(lp, torch.ones_like(lp)) + bce(ln, torch.zeros_like(ln))) * mask).sum() / mask.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
                count += len(idx)
            score = self._monitor(m_seen, m_target, dev) if len(m_rows) else 0.0
            self.history.append({"epoch": epoch, "loss": round(total / max(count, 1), 5), "monitor_ndcg@10": round(score, 5)})
            if self.verbose:
                print(f"    sasrec epoch {epoch:2d} loss {total / max(count, 1):.4f} monitor ndcg@10 {score:.4f}", flush=True)
            if score > best:
                best, since = score, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                since += 1
                if since >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.best_epoch = max(self.history, key=lambda r: r["monitor_ndcg@10"])["epoch"] if self.history else 0
        self.net.eval()
        self._dev = dev

    def _monitor(self, seen: list[np.ndarray], target: np.ndarray, dev) -> float:
        s = self._score_seqs([x + 1 for x in seen], dev)
        for r, x in enumerate(seen):
            s[r, x] = -np.inf
        return _ndcg_at_10(s, target)

    # ---- scoring -----------------------------------------------------------------------
    def _score_seqs(self, seqs: list[np.ndarray], dev, batch: int = 512) -> np.ndarray:
        import torch

        self.net.eval()
        out = []
        with torch.no_grad():
            items = self.net.item.weight[1:]                   # (n_items, d), padding row dropped
            for start in range(0, len(seqs), batch):
                x = torch.as_tensor(self._pad(seqs[start:start + batch]), device=dev)
                h = self.net(x)[:, -1, :]                      # last position = the next-item query
                out.append((h @ items.T).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.item_ids)))

    def scores(self, user_rows: np.ndarray) -> np.ndarray:
        return self._score_seqs([self.seqs[r] for r in user_rows], self._dev)


def _net_module():
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, d, heads, drop):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
            self.ff = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(drop), nn.Linear(d, d))
            self.drop = nn.Dropout(drop)

        def forward(self, x, mask, keep):
            q = self.ln1(x)
            a, _ = self.attn(q, q, q, attn_mask=mask, need_weights=False)
            x = x + self.drop(a)
            x = x + self.drop(self.ff(self.ln2(x)))
            return x * keep

    class Net(nn.Module):
        def __init__(self, n_items, d, layers, heads, max_len, drop):
            super().__init__()
            self.heads = heads
            self.item = nn.Embedding(n_items, d, padding_idx=0)
            self.pos = nn.Embedding(max_len, d)
            self.drop = nn.Dropout(drop)
            self.blocks = nn.ModuleList(Block(d, heads, drop) for _ in range(layers))
            self.ln = nn.LayerNorm(d)
            nn.init.normal_(self.item.weight, std=0.02)
            nn.init.normal_(self.pos.weight, std=0.02)
            with torch.no_grad():
                self.item.weight[0].zero_()

        def forward(self, x):
            b, length = x.shape
            keep = (x > 0).unsqueeze(-1).float()
            h = self.item(x) * (self.item.embedding_dim ** 0.5) + self.pos(torch.arange(length, device=x.device))
            h = self.drop(h) * keep
            # masked = a future position or a padding key; a position may always see itself,
            # so no row is fully masked (that would give NaN)
            # built from arange comparisons (not triu/eye) so the graph also exports to ONNX / TensorRT
            pos = torch.arange(length, device=x.device)
            causal = pos.unsqueeze(0) > pos.unsqueeze(1)          # key after query = future
            mask = causal.unsqueeze(0) | (x == 0).unsqueeze(1)
            mask = mask & ~(pos.unsqueeze(0) == pos.unsqueeze(1)).unsqueeze(0)
            mask = mask.repeat_interleave(self.heads, dim=0)
            for blk in self.blocks:
                h = blk(h, mask, keep)
            return self.ln(h)

    return Net


def _Net(*args):
    return _net_module()(*args)
