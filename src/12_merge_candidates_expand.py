import argparse
import os
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_candidates", type=str, required=True)
    parser.add_argument("--extra_candidates", type=str, required=True)
    parser.add_argument("--out_path", type=str, required=True)

    parser.add_argument("--base_k", type=int, default=1000)
    parser.add_argument("--extra_k", type=int, default=1000)
    parser.add_argument("--out_k", type=int, default=3000)
    args = parser.parse_args()

    base = pd.read_parquet(args.base_candidates).sort_values(["user", "rank"])
    extra = pd.read_parquet(args.extra_candidates).sort_values(["user", "rank"])

    base = base[base["rank"] <= args.base_k].copy()
    extra = extra[extra["rank"] <= args.extra_k].copy()

    extra_group = {u: g for u, g in extra.groupby("user")}

    rows = []
    for u, g in base.groupby("user"):
        u = int(u)
        seen = set()

        # 1) base 全保留（最多 base_k）
        for _, r in g.iterrows():
            it = int(r["item"])
            if it in seen:
                continue
            seen.add(it)
            rows.append((u, it, float(r["score"]), len(seen)))
            if len(seen) >= args.out_k:
                break

        # 2) 再追加 extra，扩容候选池
        if len(seen) < args.out_k:
            g2 = extra_group.get(u, None)
            if g2 is not None:
                for _, r in g2.iterrows():
                    it = int(r["item"])
                    if it in seen:
                        continue
                    seen.add(it)
                    # extra 分数缩小，避免干扰 base 排序（粗排会重新打分）
                    rows.append((u, it, float(r["score"]) * 1e-3, len(seen)))
                    if len(seen) >= args.out_k:
                        break

    out = pd.DataFrame(rows, columns=["user", "item", "score", "rank"])
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    out.to_parquet(args.out_path, index=False)
    print(f"✅ 已输出扩容候选: {args.out_path}")
    print("rows:", len(out), "users:", out["user"].nunique())


if __name__ == "__main__":
    main()
