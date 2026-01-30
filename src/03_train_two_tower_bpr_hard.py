import argparse
import json
import os
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F


class SeqNextItemDatasetBPR(Dataset):
    """
    训练样本：(hist_seq, seq_len, pos_item, neg_item)
    - hist_seq 来自 train 用户序列（旧->新）
    - pos_item = 下一个 item（+1，padding=0）
    - neg_item 从 itemcf 相似表里采（hard neg），不在用户历史/不等于 pos
    """
    def __init__(
        self,
        train_df: pd.DataFrame,
        itemcf_path: str,
        num_items: int,
        max_seq_len: int,
        max_steps_per_user: int,
        hard_topk: int,
        seed: int,
    ):
        self.max_seq_len = max_seq_len
        self.num_items = int(num_items)
        self.num_items_with_pad = self.num_items + 1
        self.rng = np.random.default_rng(seed)

        # 读取 itemcf 相似表：item -> list[sim_item]
        itemcf = pd.read_parquet(itemcf_path)
        itemcf = itemcf.sort_values(["item", "rank"])
        self.item2hard = {}
        for it, grp in itemcf.groupby("item"):
            sims = grp["sim_item"].astype(int).tolist()
            self.item2hard[int(it)] = sims[:hard_topk]

        # 构造用户序列
        train_df = train_df.sort_values(["user", "ts"], kind="mergesort")
        user2seq = defaultdict(list)
        for u, it in zip(train_df["user"].to_numpy(), train_df["item"].to_numpy()):
            user2seq[int(u)].append(int(it))  # 原始 0..N-1

        # 展开样本索引
        samples = []
        for u, seq in user2seq.items():
            if len(seq) < 2:
                continue
            steps = list(range(1, len(seq)))
            if max_steps_per_user > 0 and len(steps) > max_steps_per_user:
                steps = steps[-max_steps_per_user:]
            for t in steps:
                hist = seq[:t]         # 0..t-1
                pos = seq[t]           # t
                samples.append((u, hist, pos))
        self.samples = samples

        # 用户历史集合，用于过滤负样本
        self.user2set = {u: set(seq) for u, seq in user2seq.items()}

    def sample_hard_neg(self, u: int, pos_item: int) -> int:
        """从 itemcf 相似 item 里采 hard neg；不行就随机采"""
        user_set = self.user2set.get(u, set())

        hard_list = self.item2hard.get(pos_item, [])
        if hard_list:
            # 多次尝试找到合法 hard neg
            for _ in range(20):
                neg = int(hard_list[self.rng.integers(0, len(hard_list))])
                if neg != pos_item and neg not in user_set and 0 <= neg < self.num_items:
                    return neg

        # fallback：随机负采样
        while True:
            neg = int(self.rng.integers(0, self.num_items))
            if neg != pos_item and neg not in user_set:
                return neg

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        u, hist, pos = self.samples[idx]
        hist = hist[-self.max_seq_len:]
        seq_len = len(hist)

        # padding=0，真实 item_id +1
        x = np.zeros(self.max_seq_len, dtype=np.int64)
        if seq_len > 0:
            x[:seq_len] = (np.array(hist, dtype=np.int64) + 1)

        pos_id = np.int64(pos + 1)
        neg = self.sample_hard_neg(u, pos)
        neg_id = np.int64(neg + 1)

        return x, np.int64(seq_len), pos_id, neg_id


class TwoTowerBPR(nn.Module):
    """
    用户塔：混合池化（mean + recency weighted）
    商品塔：item embedding
    相似度：内积（可 normalize）
    """
    def __init__(self, num_items_with_pad: int, dim: int, alpha: float, beta: float, normalize: bool):
        super().__init__()
        self.item_emb = nn.Embedding(num_items_with_pad, dim, padding_idx=0)
        nn.init.normal_(self.item_emb.weight, std=0.01)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.normalize = bool(normalize)

    def encode_user(self, hist_seq, seq_len):
        emb = self.item_emb(hist_seq)  # [B,L,D]
        B, L, D = emb.shape
        mask = (hist_seq != 0).float().unsqueeze(-1)

        # mean（长期）
        emb_sum = (emb * mask).sum(dim=1)
        denom_mean = seq_len.clamp_min(1).unsqueeze(1).float()
        u_mean = emb_sum / denom_mean

        # recency（近期）
        pos = torch.arange(L, device=emb.device).float()
        w = torch.exp(self.alpha * pos).view(1, L, 1).expand(B, L, 1)
        w = w * mask
        denom = w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        w = w / denom
        u_recent = (emb * w).sum(dim=1)

        u = (1.0 - self.beta) * u_mean + self.beta * u_recent
        if self.normalize:
            u = F.normalize(u, dim=1)
        return u

    def encode_item(self, item_id):
        v = self.item_emb(item_id)
        if self.normalize:
            v = F.normalize(v, dim=1)
        return v

    def score(self, u_vec, item_id):
        v = self.encode_item(item_id)
        return (u_vec * v).sum(dim=1)


def bpr_loss(pos_score, neg_score):
    return -torch.log(torch.sigmoid(pos_score - neg_score) + 1e-12).mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--itemcf_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)

    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--max_seq_len", type=int, default=50)
    parser.add_argument("--max_steps_per_user", type=int, default=50)
    parser.add_argument("--hard_topk", type=int, default=100, help="每个 pos item 的 hard neg 候选数")

    parser.add_argument("--alpha", type=float, default=0.12)
    parser.add_argument("--beta", type=float, default=0.35)
    parser.add_argument("--normalize", action="store_true", help="是否对 u/v 做 L2 normalize")

    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-6)

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train = pd.read_parquet(args.train_path)
    num_items = int(train["item"].max()) + 1
    print(f"num_items={num_items:,}  train_interactions={len(train):,}")

    ds = SeqNextItemDatasetBPR(
        train_df=train,
        itemcf_path=args.itemcf_path,
        num_items=num_items,
        max_seq_len=args.max_seq_len,
        max_steps_per_user=args.max_steps_per_user,
        hard_topk=args.hard_topk,
        seed=args.seed,
    )
    print(f"训练样本数(samples)={len(ds):,}")

    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = TwoTowerBPR(num_items_with_pad=num_items + 1, dim=args.dim, alpha=args.alpha, beta=args.beta, normalize=args.normalize).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    model.train()
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        n = 0
        for hist, seqlen, pos, neg in dl:
            hist = hist.to(device, non_blocking=True)
            seqlen = seqlen.to(device, non_blocking=True)
            pos = pos.to(device, non_blocking=True)
            neg = neg.to(device, non_blocking=True)

            u = model.encode_user(hist, seqlen)
            pos_s = model.score(u, pos)
            neg_s = model.score(u, neg)
            loss = bpr_loss(pos_s, neg_s)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total += float(loss.item())
            n += 1
        print(f"Epoch {epoch:02d}/{args.epochs}  loss={total/max(1,n):.6f}")

    torch.save(model.item_emb.weight.detach().cpu(), os.path.join(args.out_dir, "item_emb.pt"))
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print("✅ Two-Tower BPR(hardneg) 训练完成：")
    print(os.path.join(args.out_dir, "item_emb.pt"))


if __name__ == "__main__":
    main()
