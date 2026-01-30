import argparse
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
import joblib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, required=True, help="train.parquet（统计热度/活跃）")
    parser.add_argument("--val_path", type=str, required=True, help="val.parquet（监督标签）")
    parser.add_argument("--candidates", type=str, required=True, help="召回候选池（Top1000/Top2000都可）")
    parser.add_argument("--out_dir", type=str, required=True)

    parser.add_argument("--neg_per_user", type=int, default=30)
    parser.add_argument("--topk_out", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    train = pd.read_parquet(args.train_path)
    val = pd.read_parquet(args.val_path)[["user", "item"]]
    cand = pd.read_parquet(args.candidates)

    # 热度/活跃度特征（轻量）
    item_pop = train["item"].value_counts().to_dict()
    user_act = train["user"].value_counts().to_dict()

    # 为了采样快：预先按 user 分组索引
    cand = cand.sort_values(["user", "rank"])
    cand_group = {u: g for u, g in cand.groupby("user")}

    X, y = [], []
    skipped = 0
    for u, gt in zip(val["user"].to_numpy(), val["item"].to_numpy()):
        u = int(u); gt = int(gt)
        g = cand_group.get(u, None)
        if g is None:
            skipped += 1
            continue

        # 正样本必须在候选里，否则跳过
        pos_rows = g[g["item"] == gt]
        if len(pos_rows) == 0:
            continue

        pos = pos_rows.iloc[0]
        X.append([
            float(pos["score"]),
            np.log1p(item_pop.get(gt, 0)),
            np.log1p(user_act.get(u, 0)),
        ])
        y.append(1)

        neg_pool = g[g["item"] != gt]
        if len(neg_pool) == 0:
            continue
        take = min(args.neg_per_user, len(neg_pool))
        neg_idx = rng.choice(len(neg_pool), size=take, replace=False)
        neg_rows = neg_pool.iloc[neg_idx]

        for _, r in neg_rows.iterrows():
            it = int(r["item"])
            X.append([
                float(r["score"]),
                np.log1p(item_pop.get(it, 0)),
                np.log1p(user_act.get(u, 0)),
            ])
            y.append(0)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    print(f"训练样本: {len(y):,}  正: {int(y.sum()):,}  负: {int((y==0).sum()):,}  skipped_users: {skipped:,}")

    clf = LogisticRegression(max_iter=200, n_jobs=4, class_weight="balanced")
    clf.fit(X, y)

    prob = clf.predict_proba(X)[:, 1]
    print(f"Train AUC={roc_auc_score(y, prob):.4f}  LogLoss={log_loss(y, prob):.4f}")

    model_path = os.path.join(args.out_dir, "lr_prerank.joblib")
    joblib.dump(clf, model_path)
    print("✅ 保存粗排模型:", model_path)

    # 对全量候选打分并取 topk_out（用于精排或直接评估）
    feat_all = np.vstack([
        cand["score"].to_numpy(np.float32),
        np.log1p(cand["item"].map(lambda x: item_pop.get(int(x), 0)).to_numpy(np.float32)),
        np.log1p(cand["user"].map(lambda x: user_act.get(int(x), 0)).to_numpy(np.float32)),
    ]).T
    cand["prerank_score"] = clf.predict_proba(feat_all)[:, 1]

    top = cand.sort_values(["user", "prerank_score"], ascending=[True, False]) \
              .groupby("user").head(args.topk_out).copy()
    top["rank"] = top.groupby("user").cumcount() + 1

    out_path = os.path.join(args.out_dir, f"candidates_top{args.topk_out}.parquet")
    top[["user", "item", "prerank_score", "rank"]].to_parquet(out_path, index=False)
    print("✅ 输出粗排候选:", out_path)


if __name__ == "__main__":
    main()
