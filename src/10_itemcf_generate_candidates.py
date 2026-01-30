import argparse
import os
from collections import defaultdict

import pandas as pd


def build_user_hist(train_df: pd.DataFrame, max_hist: int):
    train_df = train_df.sort_values(["user", "ts"], kind="mergesort")
    user2hist = defaultdict(list)
    user2pos = defaultdict(set)
    for u, it in zip(train_df["user"].to_numpy(), train_df["item"].to_numpy()):
        u = int(u); it = int(it)
        user2hist[u].append(it)
        user2pos[u].add(it)
    for u in list(user2hist.keys()):
        if max_hist > 0 and len(user2hist[u]) > max_hist:
            user2hist[u] = user2hist[u][-max_hist:]
    return user2hist, user2pos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--test_path", type=str, required=True)
    parser.add_argument("--itemcf_path", type=str, required=True)
    parser.add_argument("--out_path", type=str, required=True)

    parser.add_argument("--max_hist", type=int, default=30, help="用多少个最近历史 item")
    parser.add_argument("--per_item_top", type=int, default=200, help="每个历史 item 取多少相似 item")
    parser.add_argument("--topk", type=int, default=1000, help="每用户最终候选数")
    args = parser.parse_args()

    train = pd.read_parquet(args.train_path)
    test = pd.read_parquet(args.test_path)
    users = sorted(test["user"].unique().tolist())

    itemcf = pd.read_parquet(args.itemcf_path)
    # item -> list[(sim_item, sim)] 按 rank 排好
    item2sims = {}
    for it, grp in itemcf.groupby("item"):
        grp = grp.sort_values("rank")
        item2sims[int(it)] = list(zip(grp["sim_item"].astype(int).tolist(), grp["sim"].astype(float).tolist()))

    user2hist, user2pos = build_user_hist(train, args.max_hist)

    rows = []
    for idx_u, u in enumerate(users):
        hist = user2hist.get(u, [])
        if not hist:
            continue
        pos = user2pos.get(u, set())

        # 用 dict 累加相似度
        score_map = {}
        # 只用最近 max_hist 个（已经截断）
        for h in hist:
            sims = item2sims.get(int(h), [])
            for sim_item, sim in sims[: args.per_item_top]:
                if sim_item in pos:
                    continue
                score_map[sim_item] = score_map.get(sim_item, 0.0) + sim

        # 取 topk
        if not score_map:
            continue
        cand = sorted(score_map.items(), key=lambda x: x[1], reverse=True)[: args.topk]
        for r, (it, sc) in enumerate(cand, start=1):
            rows.append((u, int(it), float(sc), r))

        if (idx_u + 1) % 2000 == 0:
            print(f"已处理用户: {idx_u+1:,}/{len(users):,}")

    out = pd.DataFrame(rows, columns=["user", "item", "score", "rank"])
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    out.to_parquet(args.out_path, index=False)
    print(f"✅ 已输出 ItemCF 候选: {args.out_path}")
    print(out.head())


if __name__ == "__main__":
    main()
