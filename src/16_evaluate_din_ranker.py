import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F


def ndcg_from_rank(rank: int, k: int) -> float:
    if rank <= 0 or rank > k:
        return 0.0
    return 1.0 / np.log2(rank + 1)


class DINRanker(nn.Module):
    def __init__(self, num_items_with_pad: int, dim: int, hidden):
        super().__init__()
        self.item_emb = nn.Embedding(num_items_with_pad, dim, padding_idx=0)
        nn.init.normal_(self.item_emb.weight, std=0.01)

        self.attn_fc = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.ReLU(),
            nn.Linear(dim, 1)
        )

        mlp_in = dim * 2 + 1
        layers = []
        prev = mlp_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.mlp = nn.Sequential(*layers)

    def forward(self, hist_seq, target_item, prerank_score):
        hist_emb = self.item_emb(hist_seq)          # [B,L,D]
        tgt_emb = self.item_emb(target_item)        # [B,D]
        B, L, D = hist_emb.shape
        tgt_expand = tgt_emb.unsqueeze(1).expand(B, L, D)

        x = torch.cat([hist_emb, tgt_expand, hist_emb * tgt_expand], dim=-1)
        attn_logits = self.attn_fc(x).squeeze(-1)

        mask = (hist_seq != 0)
        attn_logits = attn_logits.masked_fill(~mask, -1e9)
        attn_w = torch.softmax(attn_logits, dim=1)
        attn_hist = (hist_emb * attn_w.unsqueeze(-1)).sum(dim=1)

        pr = prerank_score.view(-1, 1)
        feat = torch.cat([attn_hist, tgt_emb, pr], dim=1)
        logit = self.mlp(feat).squeeze(-1)
        return logit


def build_hist_from_train_val(train_df: pd.DataFrame, val_df: pd.DataFrame, max_seq_len: int):
    """
    test 时历史应包含 train + val（因为 test 在 val 之后）
    返回 user -> hist(list[item_id]) （item_id 为 0..N-1）
    """
    df = pd.concat([train_df[["user", "item", "ts"]], val_df[["user", "item", "ts"]]], axis=0)
    df = df.sort_values(["user", "ts"], kind="mergesort")
    user2hist = {}
    for u, grp in df.groupby("user"):
        seq = grp["item"].astype(int).tolist()
        user2hist[int(u)] = seq[-max_seq_len:]
    return user2hist


def eval_from_rank(cand_df: pd.DataFrame, gt_df: pd.DataFrame, k_list):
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
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--val_path", type=str, required=True)
    parser.add_argument("--test_path", type=str, required=True)
    parser.add_argument("--prerank_top200", type=str, required=True)

    parser.add_argument("--din_ckpt", type=str, required=True)
    parser.add_argument("--num_items", type=int, required=True, help="原始 item 数（不含padding）")
    parser.add_argument("--max_seq_len", type=int, default=50)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 32])

    parser.add_argument("--k_list", type=int, nargs="+", default=[20, 50, 100, 200])
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    train = pd.read_parquet(args.train_path)
    val = pd.read_parquet(args.val_path)
    test = pd.read_parquet(args.test_path)[["user", "item"]]
    pre = pd.read_parquet(args.prerank_top200)  # [user,item,prerank_score,rank]

    # 构造 test 时的历史（train+val）
    user2hist = build_hist_from_train_val(train, val, args.max_seq_len)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = DINRanker(num_items_with_pad=args.num_items + 1, dim=args.dim, hidden=args.hidden).to(device)
    sd = torch.load(args.din_ckpt, map_location=device)
    model.load_state_dict(sd)
    model.eval()

    # 对每个用户的 top200 用 DIN 打分
    rows = []
    with torch.no_grad():
        for u, grp in pre.groupby("user"):
            u = int(u)
            hist = user2hist.get(u, [])
            if len(hist) == 0:
                continue

            # hist -> padding +1
            h = np.zeros(args.max_seq_len, dtype=np.int64)
            h[:len(hist)] = np.array(hist, dtype=np.int64) + 1
            hist_tensor = torch.tensor(h, device=device).view(1, -1)  # [1,L]

            items = grp["item"].astype(int).tolist()
            pr_scores = grp["prerank_score"].astype(float).tolist()

            # 批量打分（把该用户 200 个候选一起算）
            tgt = torch.tensor([it + 1 for it in items], device=device, dtype=torch.long)  # [C]
            pr = torch.tensor(pr_scores, device=device, dtype=torch.float32)               # [C]
            hist_batch = hist_tensor.expand(len(items), -1)                                # [C,L]

            logits = model(hist_batch, tgt, pr)
            scores = torch.sigmoid(logits).cpu().numpy()

            # 排序取 rank
            order = np.argsort(-scores)
            for r, idx_i in enumerate(order, start=1):
                rows.append((u, items[int(idx_i)], float(scores[int(idx_i)]), r))

    din_rank = pd.DataFrame(rows, columns=["user", "item", "din_score", "rank"])

    # 对比：Pre-rank 本身的 top200
    pre_rank = pre[["user", "item", "rank"]].copy()

    r_pre = eval_from_rank(pre_rank, test, args.k_list)
    r_din = eval_from_rank(din_rank[["user", "item", "rank"]], test, args.k_list)

    print("=== 对比：Pre-rank Top200 vs DIN Top200（在 test 上）===")
    for k in args.k_list:
        h1, n1 = r_pre[k]
        h2, n2 = r_din[k]
        print(f"K={k:3d} | Pre-rank HR={h1:.4f} NDCG={n1:.4f}  ||  DIN HR={h2:.4f} NDCG={n2:.4f}")


if __name__ == "__main__":
    main()
