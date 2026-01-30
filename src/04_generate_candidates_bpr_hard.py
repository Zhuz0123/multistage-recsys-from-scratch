import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def build_user_hist(train_df: pd.DataFrame, max_seq_len: int):
    train_df = train_df.sort_values(["user", "ts"], kind="mergesort")
    user2hist = defaultdict(list)
    user2posset = defaultdict(set)
    for u, it in zip(train_df["user"].to_numpy(), train_df["item"].to_numpy()):
        u = int(u); it = int(it)
        user2hist[u].append(it)      # 0..N-1
        user2posset[u].add(it)
    for u in list(user2hist.keys()):
        if len(user2hist[u]) > max_seq_len:
            user2hist[u] = user2hist[u][-max_seq_len:]
    return user2hist, user2posset


def hybrid_pool(item_emb_pad, hist_items, alpha, beta, normalize):
    # hist_items: 0..N-1
    if not hist_items:
        return None
    idx = torch.tensor([it + 1 for it in hist_items], device=item_emb_pad.device, dtype=torch.long)  # +1
    emb = item_emb_pad.index_select(0, idx)  # [L,D]
    L = emb.size(0)

    u_mean = emb.mean(dim=0)

    pos = torch.arange(L, device=item_emb_pad.device).float()
    w = torch.exp(alpha * pos)
    w = w / w.sum().clamp_min(1e-12)
    u_recent = (emb * w.view(L, 1)).sum(dim=0)

    u = (1.0 - beta) * u_mean + beta * u_recent
    if normalize:
        u = F.normalize(u, dim=0)
    return u


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--test_path", type=str, required=True)
    parser.add_argument("--item_emb_path", type=str, required=True)
    parser.add_argument("--out_path", type=str, required=True)

    parser.add_argument("--topk", type=int, default=1000)
    parser.add_argument("--max_seq_len", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.12)
    parser.add_argument("--beta", type=float, default=0.35)
    parser.add_argument("--normalize", action="store_true")

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--score_batch_items", type=int, default=4096)
    args = parser.parse_args()

    train = pd.read_parquet(args.train_path)
    test = pd.read_parquet(args.test_path)
    users = sorted(test["user"].unique().tolist())
    print(f"需要生成候选的用户数: {len(users):,}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    item_emb = torch.load(args.item_emb_path, map_location=device).to(device)  # [N+1,D]
    num_items = item_emb.size(0) - 1
    print(f"item_emb: {num_items+1} x {item_emb.size(1)}")

    real_item_emb = item_emb[1:]
    if args.normalize:
        real_item_emb = F.normalize(real_item_emb, dim=1)

    user2hist, user2posset = build_user_hist(train, args.max_seq_len)

    block = args.score_batch_items
    rows = []
    for idx_u, u in enumerate(users):
        hist = user2hist.get(u, [])
        if not hist:
            continue
        u_emb = hybrid_pool(item_emb, hist, args.alpha, args.beta, args.normalize)
        if u_emb is None:
            continue
        u_emb = u_emb.view(1, -1)

        scores_all = []
        for s in range(0, num_items, block):
            e = min(s + block, num_items)
            part = real_item_emb[s:e]
            scores = (u_emb @ part.t()).squeeze(0)
            scores_all.append(scores)
        scores = torch.cat(scores_all, dim=0)

        # mask train seen
        pos = user2posset.get(u, set())
        if pos:
            pos_idx = torch.tensor(list(pos), device=device, dtype=torch.long)
            scores.index_fill_(0, pos_idx, -1e9)

        topk = min(args.topk, num_items)
        top_scores, top_idx = torch.topk(scores, k=topk)
        for r, (it, sc) in enumerate(zip(top_idx.tolist(), top_scores.tolist()), start=1):
            rows.append((u, int(it), float(sc), r))

        if (idx_u + 1) % 2000 == 0:
            print(f"已处理用户: {idx_u+1:,}/{len(users):,}")

    out = pd.DataFrame(rows, columns=["user", "item", "score", "rank"])
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    out.to_parquet(args.out_path, index=False)
    print(f"✅ 输出候选: {args.out_path}")


if __name__ == "__main__":
    main()
