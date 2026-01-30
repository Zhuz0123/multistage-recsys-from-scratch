import argparse
import json
import os
import random
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


def build_user_hist(train_df: pd.DataFrame) -> Dict[int, List[int]]:
    """从 train 构造用户历史序列（按时间排序，item_id 仍是 0..N-1）"""
    train_df = train_df.sort_values(["user", "ts"], kind="mergesort")
    user2hist: Dict[int, List[int]] = {}
    for u, it in zip(train_df["user"].to_numpy(), train_df["item"].to_numpy()):
        u = int(u); it = int(it)
        user2hist.setdefault(u, []).append(it)
    return user2hist


class DINDataset(Dataset):
    """
    精排训练数据：
    - 历史序列：来自 train（val 之前）
    - 正样本：val item（每用户1个）
    - 负样本：从粗排 top200 中采样（排除正样本、排除历史已交互）
    - 特征：prerank_score（粗排打分）
    """
    def __init__(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        prerank_top200: pd.DataFrame,
        num_items: int,
        max_seq_len: int = 50,
        neg_per_user: int = 50,
        seed: int = 2026,
    ):
        self.max_seq_len = max_seq_len
        self.neg_per_user = neg_per_user
        self.rng = np.random.default_rng(seed)

        self.user2hist = build_user_hist(train_df)
        # 历史集合（用于过滤负样本）
        self.user2posset: Dict[int, Set[int]] = {
            u: set(seq) for u, seq in self.user2hist.items()
        }

        # 把粗排候选按 user 分组：{u: [(item, score), ...]}
        prerank_top200 = prerank_top200.sort_values(["user", "rank"])
        self.user2cand: Dict[int, List[Tuple[int, float]]] = {}
        for u, grp in prerank_top200.groupby("user"):
            u = int(u)
            self.user2cand[u] = list(zip(grp["item"].astype(int).tolist(),
                                         grp["prerank_score"].astype(float).tolist()))

        # val ground truth
        val_df = val_df[["user", "item"]].copy()
        self.users = val_df["user"].astype(int).tolist()
        self.gt = dict(zip(val_df["user"].astype(int).tolist(), val_df["item"].astype(int).tolist()))

        # 生成样本索引：每用户 1 正 + neg_per_user 负
        # 为了 DataLoader 简单，我们把样本展开成 list
        self.samples = []
        for u in self.users:
            if u not in self.user2hist or u not in self.user2cand:
                continue
            pos_item = self.gt[u]
            # 正样本
            self.samples.append((u, pos_item, 1))
            # 负样本池：来自 top200 候选
            pool = self.user2cand[u]
            if not pool:
                continue
            # 采样负例
            negs = []
            tries = 0
            while len(negs) < self.neg_per_user and tries < self.neg_per_user * 20:
                tries += 1
                it, _ = pool[self.rng.integers(0, len(pool))]
                if it == pos_item:
                    continue
                if it in self.user2posset.get(u, set()):
                    continue
                negs.append(it)
            for it in negs:
                self.samples.append((u, it, 0))

        self.num_items = int(num_items)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        u, item, label = self.samples[idx]
        hist = self.user2hist[u][-self.max_seq_len:]  # 最近 max_seq_len

        # DIN 使用 padding=0，所以真实 item_id +1
        hist_ids = np.zeros(self.max_seq_len, dtype=np.int64)
        if len(hist) > 0:
            hist_ids[:len(hist)] = (np.array(hist, dtype=np.int64) + 1)

        seq_len = np.int64(len(hist))

        # target item +1
        target = np.int64(item + 1)

        # prerank_score（如果 item 不在候选里就给0）
        pr_score = 0.0
        for it, sc in self.user2cand.get(u, []):
            if it == item:
                pr_score = float(sc)
                break

        return hist_ids, seq_len, target, np.float32(pr_score), np.float32(label)


class DINRanker(nn.Module):
    """
    一个简洁版 DIN：
    - item embedding
    - attention: 用 target 与 hist 做匹配，得到加权历史向量
    - MLP: [attn_hist, target_emb, prerank_score] -> logit
    """
    def __init__(self, num_items_with_pad: int, dim: int, hidden: List[int]):
        super().__init__()
        self.item_emb = nn.Embedding(num_items_with_pad, dim, padding_idx=0)
        nn.init.normal_(self.item_emb.weight, std=0.01)

        # attention MLP：输入 [hist, target, hist*target]
        self.attn_fc = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.ReLU(),
            nn.Linear(dim, 1)
        )

        # 排序 MLP
        mlp_in = dim * 2 + 1  # [attn_hist(dim), target(dim), prerank_score(1)]
        layers = []
        prev = mlp_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.mlp = nn.Sequential(*layers)

    def forward(self, hist_seq, seq_len, target_item, prerank_score):
        # hist_seq: [B,L], target_item: [B]
        hist_emb = self.item_emb(hist_seq)          # [B,L,D]
        tgt_emb = self.item_emb(target_item)        # [B,D]

        B, L, D = hist_emb.shape
        tgt_expand = tgt_emb.unsqueeze(1).expand(B, L, D)  # [B,L,D]

        # attention score
        x = torch.cat([hist_emb, tgt_expand, hist_emb * tgt_expand], dim=-1)  # [B,L,3D]
        attn_logits = self.attn_fc(x).squeeze(-1)  # [B,L]

        # mask padding
        mask = (hist_seq != 0)
        attn_logits = attn_logits.masked_fill(~mask, -1e9)
        attn_w = torch.softmax(attn_logits, dim=1)  # [B,L]
        attn_hist = (hist_emb * attn_w.unsqueeze(-1)).sum(dim=1)  # [B,D]

        # 拼接特征
        pr = prerank_score.view(-1, 1)              # [B,1]
        feat = torch.cat([attn_hist, tgt_emb, pr], dim=1)  # [B, 2D+1]
        logit = self.mlp(feat).squeeze(-1)          # [B]
        return logit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--val_path", type=str, required=True)
    parser.add_argument("--prerank_top200", type=str, required=True, help="粗排输出（用于采负样本与 pr_score 特征）")
    parser.add_argument("--out_dir", type=str, required=True)

    parser.add_argument("--max_seq_len", type=int, default=50)
    parser.add_argument("--neg_per_user", type=int, default=50)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 32])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 固定随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train = pd.read_parquet(args.train_path)
    val = pd.read_parquet(args.val_path)
    pre = pd.read_parquet(args.prerank_top200)

    num_items = int(train["item"].max()) + 1  # item id: 0..num_items-1
    print(f"num_items={num_items:,}  train={len(train):,}  val={len(val):,}")

    ds = DINDataset(
        train_df=train,
        val_df=val,
        prerank_top200=pre,
        num_items=num_items,
        max_seq_len=args.max_seq_len,
        neg_per_user=args.neg_per_user,
        seed=args.seed,
    )
    print(f"DIN 训练样本数: {len(ds):,}")

    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = DINRanker(num_items_with_pad=num_items + 1, dim=args.dim, hidden=args.hidden).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        n = 0
        for hist, seqlen, target, pr_score, label in dl:
            hist = hist.to(device, non_blocking=True)
            seqlen = seqlen.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            pr_score = pr_score.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)

            logit = model(hist, seqlen, target, pr_score)
            loss = loss_fn(logit, label)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total += float(loss.item())
            n += 1

        print(f"Epoch {epoch:02d}/{args.epochs}  loss={total/max(1,n):.6f}")

    # 保存模型
    torch.save(model.state_dict(), os.path.join(args.out_dir, "din.pt"))
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print("✅ DIN 精排训练完成：")
    print(os.path.join(args.out_dir, "din.pt"))


if __name__ == "__main__":
    main()
