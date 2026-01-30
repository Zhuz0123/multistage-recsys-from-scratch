import argparse
import os
import pandas as pd
import numpy as np


def build_popular_items(train_df: pd.DataFrame, topn: int) -> pd.DataFrame:
    """统计训练集商品热度，返回 topn item 及其热度分数"""
    cnt = train_df["item"].value_counts().head(topn)
    pop = cnt.reset_index()
    pop.columns = ["item", "pop_cnt"]
    # 转一个归一化分数，方便当作score（可选）
    pop["pop_score"] = pop["pop_cnt"] / pop["pop_cnt"].max()
    return pop[["item", "pop_score"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vec_candidates", type=str, required=True, help="向量召回候选 parquet（含 user,item,score,rank）")
    parser.add_argument("--train_path", type=str, required=True, help="训练集 parquet（用于统计热门）")
    parser.add_argument("--out_path", type=str, required=True)

    parser.add_argument("--vec_k", type=int, default=800, help="每个用户保留向量召回前 vec_k")
    parser.add_argument("--pop_k", type=int, default=400, help="热门召回 top pop_k")
    parser.add_argument("--out_k", type=int, default=1000, help="最终每用户候选数")

    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)

    vec = pd.read_parquet(args.vec_candidates)
    train = pd.read_parquet(args.train_path)

    # 1) 统计热门商品列表
    pop_items = build_popular_items(train, topn=args.pop_k)
    pop_list = pop_items["item"].tolist()
    pop_score_map = dict(zip(pop_items["item"], pop_items["pop_score"]))

    # 2) 只保留向量召回 top vec_k
    vec = vec[vec["rank"] <= args.vec_k].copy()

    # 3) 构造每个用户的训练已交互集合（避免把训练见过的 item 再召回）
    user_pos = train.groupby("user")["item"].apply(set).to_dict()

    # 4) 对每个用户做 union 去重并截断到 out_k
    out_rows = []
    for u, grp in vec.groupby("user"):
        u = int(u)
        seen = set()
        # 训练中交互过的不推荐（召回阶段一般会过滤）
        pos_set = user_pos.get(u, set())

        # 4.1 先放向量召回（按rank顺序）
        grp = grp.sort_values("rank")
        for _, r in grp.iterrows():
            it = int(r["item"])
            if it in pos_set:
                continue
            if it in seen:
                continue
            seen.add(it)
            out_rows.append((u, it, float(r["score"]), len(seen)))  # rank 用 seen 的大小
            if len(seen) >= args.out_k:
                break

        # 4.2 不够再用热门补齐（按热度顺序）
        if len(seen) < args.out_k:
            for it in pop_list:
                if it in pos_set:
                    continue
                if it in seen:
                    continue
                seen.add(it)
                # 给热门一个较小但递减的分数，确保通常排在向量召回之后
                sc = float(pop_score_map.get(it, 0.0)) * 1e-3
                out_rows.append((u, int(it), sc, len(seen)))
                if len(seen) >= args.out_k:
                    break

    out = pd.DataFrame(out_rows, columns=["user", "item", "score", "rank"])
    out.to_parquet(args.out_path, index=False)
    print(f"✅ 已输出融合候选: {args.out_path}")
    print("候选行数:", len(out), "用户数:", out["user"].nunique())
    print(out.head())


if __name__ == "__main__":
    main()
