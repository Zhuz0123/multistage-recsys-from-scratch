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
        u = int(u)
        it = int(it)
        user2hist[u].append(it + 1)      # +1: padding=0
        user2posset[u].add(it + 1)

    for u in list(user2hist.keys()):
        if len(user2hist[u]) > max_seq_len:
            user2hist[u] = user2hist[u][-max_seq_len:]

    return user2hist, user2posset


def hybrid_user_emb(item_emb: torch.Tensor, hist: list[int], alpha: float, beta: float) -> torch.Tensor:
    """
    混合池化（与训练一致）
    u = normalize((1-beta)*mean + beta*recency_weighted)
    """
    idx = torch.tensor(hist, dtype=torch.long, device=item_emb.device)  # [L]
    emb = item_emb.index_select(0, idx)                                 # [L,D]
    L = emb.size(0)

    # mean
    u_mean = emb.mean(dim=0)                                            # [D]

    # recency weighted
    pos = torch.arange(L, device=item_emb.device).float()
    w = torch.exp(alpha * pos)
    w = w / w.sum().clamp_min(1e-12)
    u_recent = (emb * w.view(L, 1)).sum(dim=0)

    u = (1.0 - beta) * u_mean + beta * u_recent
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
    parser.add_argument("--beta", type=float, default=0.4)

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--score_batch_items", type=int, default=4096)
    args = parser.parse_args()

    train = pd.read_parquet(args.train_path)
    test = pd.read_parquet(args.test_path)
    users = sorted(test["user"].unique().tolist())
    print(f"需要生成候选的用户数: {len(users):,}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    item_emb = torch.load(args.item_emb_path, map_location=device).to(device)  # [num_items+1, D]
    num_items_with_pad, dim = item_emb.shape
    print(f"item_emb: {num_items_with_pad} x {dim} (包含padding=0)")

    user2hist, user2posset = build_user_hist(train, args.max_seq_len)

    # 只对真实商品(1..num_items)检索
    real_item_emb = item_emb[1:]  # [num_items, D]
    real_item_emb = F.normalize(real_item_emb, dim=1)
    num_items = real_item_emb.size(0)
    topk = min(args.topk, num_items)

    results = []
    block = args.score_batch_items

    for idx_u, u in enumerate(users):
        hist = user2hist.get(u, [])
        if len(hist) == 0:
            continue

        u_emb = hybrid_user_emb(item_emb, hist, args.alpha, args.beta).view(1, -1)

        # 分块算分，省显存
        scores_all = []
        for s in range(0, num_items, block):
            e = min(s + block, num_items)
            part = real_item_emb[s:e]
            scores = (u_emb @ part.t()).squeeze(0)
            scores_all.append(scores)
        scores = torch.cat(scores_all, dim=0)

        # mask 训练集中出现过的 item
        pos = user2posset.get(u, set())
        if pos:
            pos_idx = torch.tensor([p - 1 for p in pos], device=device, dtype=torch.long)
            scores.index_fill_(0, pos_idx, -1e9)

        top_scores, top_idx = torch.topk(scores, k=topk, largest=True)
        for r, (it0, sc) in enumerate(zip(top_idx.tolist(), top_scores.tolist()), start=1):
            results.append((u, int(it0), float(sc), r))

        if (idx_u + 1) % 2000 == 0:
            print(f"已处理用户: {idx_u+1:,}/{len(users):,}")

    out_df = pd.DataFrame(results, columns=["user", "item", "score", "rank"])
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    out_df.to_parquet(args.out_path, index=False)
    print(f"✅ 已输出候选: {args.out_path}")
    print(out_df.head())


if __name__ == "__main__":
    main()
