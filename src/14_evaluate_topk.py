import argparse
import pandas as pd
import numpy as np


def ndcg_from_rank(rank: int, k: int) -> float:
    if rank <= 0 or rank > k:
        return 0.0
    return 1.0 / np.log2(rank + 1)


def eval_topk(cand_df: pd.DataFrame, gt_df: pd.DataFrame, k_list):
    """
    cand_df: [user, item, rank] 每用户 rank 从1开始
    gt_df:   [user, item] 每用户一个真实 item
    """
    merged = cand_df.merge(gt_df, on=["user", "item"], how="right")
    merged["rank"] = merged["rank"].fillna(10**9).astype(np.int64)

    res = {}
    for k in k_list:
        hit = (merged["rank"] <= k).mean()
        ndcg = merged["rank"].apply(lambda r: ndcg_from_rank(int(r), k)).mean()
        res[k] = (hit, ndcg)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recall_pool", type=str, required=True, help="召回候选池（如 top2000）")
    parser.add_argument("--prerank_top", type=str, required=True, help="粗排输出 top200")
    parser.add_argument("--test_path", type=str, required=True)
    parser.add_argument("--k_list", type=int, nargs="+", default=[20, 50, 100, 200])
    args = parser.parse_args()

    gt = pd.read_parquet(args.test_path)[["user", "item"]]

    # 方案1：召回直接取前200
    recall = pd.read_parquet(args.recall_pool)[["user", "item", "rank"]]
    recall200 = recall[recall["rank"] <= 200].copy()

    # 方案2：粗排 top200（已经是 1..200）
    pre = pd.read_parquet(args.prerank_top)[["user", "item", "rank"]]

    r1 = eval_topk(recall200, gt, args.k_list)
    r2 = eval_topk(pre, gt, args.k_list)

    print("=== 对比：Recall Top200 vs Pre-rank Top200（在 test 上）===")
    for k in args.k_list:
        hit1, ndcg1 = r1[k]
        hit2, ndcg2 = r2[k]
        print(f"K={k:3d} | Recall  HR={hit1:.4f} NDCG={ndcg1:.4f}  ||  Pre-rank HR={hit2:.4f} NDCG={ndcg2:.4f}")


if __name__ == "__main__":
    main()
