import argparse
import os
from collections import defaultdict, Counter

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)

    parser.add_argument("--max_per_user", type=int, default=50, help="每个用户最多取多少个最近交互构建共现（控复杂度）")
    parser.add_argument("--topk", type=int, default=200, help="每个 item 保留 topk 相似 item")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    train = pd.read_parquet(args.train_path).sort_values(["user", "ts"], kind="mergesort")

    # item 出现次数
    item_cnt = train["item"].value_counts().to_dict()

    # 共现计数：cooc[i][j] = count
    cooc = defaultdict(Counter)

    # 按用户遍历序列构建共现（只用最近 max_per_user 个，避免 O(L^2) 太大）
    for u, grp in train.groupby("user"):
        items = grp["item"].tolist()
        if args.max_per_user > 0 and len(items) > args.max_per_user:
            items = items[-args.max_per_user:]
        # 去重与否：这里不去重，保留序列重复会增加共现强度（也合理）
        # 计数共现
        for i in range(len(items)):
            for j in range(len(items)):
                if i == j:
                    continue
                a = items[i]
                b = items[j]
                cooc[a][b] += 1

    # 计算相似度并取 topk
    rows = []
    for a, counter in cooc.items():
        # 归一化共现（类似 cosine）
        denom_a = np.sqrt(item_cnt.get(a, 1))
        sims = []
        for b, c in counter.items():
            denom_b = np.sqrt(item_cnt.get(b, 1))
            sim = c / (denom_a * denom_b)
            sims.append((b, sim))
        sims.sort(key=lambda x: x[1], reverse=True)
        for rank, (b, sim) in enumerate(sims[: args.topk], start=1):
            rows.append((a, b, float(sim), rank))

    out_path = os.path.join(args.out_dir, f"itemcf_top{args.topk}.parquet")
    pd.DataFrame(rows, columns=["item", "sim_item", "sim", "rank"]).to_parquet(out_path, index=False)
    print(f"✅ 已输出 ItemCF 相似表: {out_path}")
    print("rows:", len(rows))


if __name__ == "__main__":
    main()
