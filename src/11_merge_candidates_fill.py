import argparse
import os
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_candidates", type=str, required=True, help="主召回候选（每用户尽量有1000）")
    parser.add_argument("--extra_candidates", type=str, required=True, help="ItemCF 候选（用来补缺）")
    parser.add_argument("--out_path", type=str, required=True)
    parser.add_argument("--out_k", type=int, default=1000)
    args = parser.parse_args()

    base = pd.read_parquet(args.base_candidates).sort_values(["user", "rank"])
    extra = pd.read_parquet(args.extra_candidates).sort_values(["user", "rank"])

    # 为了快：先把 extra 按 user 分组索引起来
    extra_group = {u: g for u, g in extra.groupby("user")}

    rows = []
    for u, g in base.groupby("user"):
        u = int(u)
        seen = set()

        # 1) 先放 base（最多 out_k）
        for _, r in g.iterrows():
            it = int(r["item"])
            if it in seen:
                continue
            seen.add(it)
            rows.append((u, it, float(r["score"]), len(seen)))
            if len(seen) >= args.out_k:
                break

        # 2) base 不够再用 extra 补齐
        if len(seen) < args.out_k:
            g2 = extra_group.get(u, None)
            if g2 is not None:
                for _, r in g2.iterrows():
                    it = int(r["item"])
                    if it in seen:
                        continue
                    seen.add(it)
                    # 给一个小权重，保证排序不扰动 base 前排
                    rows.append((u, it, float(r["score"]) * 1e-3, len(seen)))
                    if len(seen) >= args.out_k:
                        break

    out = pd.DataFrame(rows, columns=["user", "item", "score", "rank"])
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    out.to_parquet(args.out_path, index=False)
    print(f"✅ 已输出融合候选: {args.out_path}")
    print("rows:", len(out), "users:", out["user"].nunique())


if __name__ == "__main__":
    main()
