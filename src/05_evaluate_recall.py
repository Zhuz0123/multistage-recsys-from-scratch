import argparse
import pandas as pd
import numpy as np


def ndcg_at_k(rank: int, k: int) -> float:
    """如果命中且 rank<=k，返回 1/log2(rank+1)，否则 0"""
    if rank <= 0 or rank > k:
        return 0.0
    return 1.0 / np.log2(rank + 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=str, required=True, help="候选文件 candidates_topK.parquet")
    parser.add_argument("--test_path", type=str, required=True, help="test.parquet（每用户1条）")
    parser.add_argument("--k_list", type=int, nargs="+", default=[20, 50, 100, 200, 1000])
    args = parser.parse_args()

    cand = pd.read_parquet(args.candidates)
    test = pd.read_parquet(args.test_path)[["user", "item"]]

    # 候选里应该每个用户有若干行（rank 从1开始）
    # 合并：看 test item 在候选中的 rank
    merged = cand.merge(test, on=["user", "item"], how="right")  # 保留所有 test 用户
    # 若未命中，rank 会是 NaN
    merged["rank"] = merged["rank"].fillna(10**9).astype(np.int64)

    total_users = len(test)
    print(f"评估用户数: {total_users:,}")
    print(f"候选行数: {len(cand):,}  (用户数 {cand['user'].nunique():,})")

    # 计算各 K 的 HR/Recall/NDCG（这里每个用户 test 只有1个 item，所以 HR=Recall）
    for k in args.k_list:
        hit = (merged["rank"] <= k).mean()  # 命中比例
        ndcg = merged["rank"].apply(lambda r: ndcg_at_k(int(r), k)).mean()
        print(f"K={k:4d} | HR@K={hit:.4f} | Recall@K={hit:.4f} | NDCG@K={ndcg:.4f}")

    # 额外：输出命中 rank 的一些分布信息，方便你判断召回质量
    hit_ranks = merged.loc[merged["rank"] < 10**9, "rank"]
    print("\n命中用户数:", len(hit_ranks), f"({len(hit_ranks)/total_users:.2%})")
    if len(hit_ranks) > 0:
        print("命中 rank 分位数(越小越好):")
        print(hit_ranks.quantile([0.25, 0.5, 0.75, 0.9, 0.95]).to_string())


if __name__ == "__main__":
    main()
