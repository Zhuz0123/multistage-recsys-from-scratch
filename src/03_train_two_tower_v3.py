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


class SeqNextItemDataset(Dataset):
    """
    历史序列 -> 下一个商品
    padding=0，所以真实 item_id 全部 +1
    """
    def __init__(self, train_df: pd.DataFrame, num_items: int, max_seq_len: int, max_steps_per_user: int, seed: int):
        self.max_seq_len = max_seq_len
        train_df = train_df.sort_values(["user", "ts"], kind="mergesort")

        user2items = defaultdict(list)
        for u, i in zip(train_df["user"].to_numpy(), train_df["item"].to_numpy()):
            user2items[int(u)].append(int(i) + 1)

        samples = []
        for _, seq in user2items.items():
            if len(seq) < 2:
                continue
            steps = list(range(1, len(seq)))
            if max_steps_per_user > 0 and len(steps) > max_steps_per_user:
                steps = steps[-max_steps_per_user:]
            for t in steps:
                hist = seq[:t]
                target = seq[t]
                samples.append((hist, target))

        self.samples = samples
        self.num_items_with_pad = num_items + 1
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        hist, target = self.samples[idx]
        hist = hist[-self.max_seq_len:]
        seq_len = len(hist)

        x = np.zeros(self.max_seq_len, dtype=np.int64)
        x[:seq_len] = np.array(hist, dtype=np.int64)
        return x, np.int64(seq_len), np.int64(target)


class TwoTowerV3(nn.Module):
    """
    V3：混合池化
    u = normalize( (1-beta)*mean_pool + beta*recency_weighted_pool )
    logits = (u @ v^T) / temperature
    """
    def __init__(self, num_items_with_pad: int, dim: int, alpha: float, beta: float, temperature: float):
        super().__init__()
        self.item_emb = nn.Embedding(num_items_with_pad, dim, padding_idx=0)
        nn.init.normal_(self.item_emb.weight, std=0.01)

        self.alpha = float(alpha)
        self.beta = float(beta)
        self.temperature = float(temperature)

    def encode_user(self, hist_seq, seq_len):
        """
        hist_seq: [B,L], seq_len: [B]
        """
        emb = self.item_emb(hist_seq)  # [B,L,D]
        B, L, D = emb.shape
        mask = (hist_seq != 0).float().unsqueeze(-1)  # [B,L,1]

        # 1) mean pooling（长期偏好）
        emb_sum = (emb * mask).sum(dim=1)  # [B,D]
        denom_mean = seq_len.clamp_min(1).unsqueeze(1).float()  # [B,1]
        u_mean = emb_sum / denom_mean  # [B,D]

        # 2) recency weighted pooling（近期偏好）
        pos = torch.arange(L, device=emb.device).float()  # [L]
        w = torch.exp(self.alpha * pos).view(1, L, 1).expand(B, L, 1)  # [B,L,1]
        w = w * mask
        denom = w.sum(dim=1, keepdim=True).clamp_min(1e-12)  # [B,1,1]
        w = w / denom
        u_recent = (emb * w).sum(dim=1)  # [B,D]

        # 3) 混合
        u = (1.0 - self.beta) * u_mean + self.beta * u_recent
        u = F.normalize(u, dim=1)
        return u

    def encode_item(self, item_id):
        v = self.item_emb(item_id)
        v = F.normalize(v, dim=1)
        return v

    def forward_logits(self, hist_seq, seq_len, target_item):
        u = self.encode_user(hist_seq, seq_len)      # [B,D]
        v = self.encode_item(target_item)            # [B,D]
        logits = (u @ v.t()) / self.temperature      # [B,B]
        return logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)

    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--max_seq_len", type=int, default=50)
    parser.add_argument("--max_steps_per_user", type=int, default=20)

    parser.add_argument("--alpha", type=float, default=0.12, help="近期权重强度")
    parser.add_argument("--beta", type=float, default=0.4, help="混合系数：越大越偏近期")
    parser.add_argument("--temperature", type=float, default=0.12, help="logit 温度")

    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-6)

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 固定种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train = pd.read_parquet(args.train_path)
    num_items = int(train["item"].max()) + 1
    print(f"num_items={num_items:,}  train_interactions={len(train):,}")

    ds = SeqNextItemDataset(
        train_df=train,
        num_items=num_items,
        max_seq_len=args.max_seq_len,
        max_steps_per_user=args.max_steps_per_user,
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
    model = TwoTowerV3(
        num_items_with_pad=num_items + 1,
        dim=args.dim,
        alpha=args.alpha,
        beta=args.beta,
        temperature=args.temperature,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        n = 0
        for hist, seqlen, target in dl:
            hist = hist.to(device, non_blocking=True)
            seqlen = seqlen.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            logits = model.forward_logits(hist, seqlen, target)
            labels = torch.arange(logits.size(0), device=device)
            loss = loss_fn(logits, labels)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total += float(loss.item())
            n += 1

        print(f"Epoch {epoch:02d}/{args.epochs}  loss={total/max(1,n):.6f}")

    # 保存 item embedding（含 padding=0）
    item_emb = model.item_emb.weight.detach().cpu()
    torch.save(item_emb, os.path.join(args.out_dir, "item_emb.pt"))

    cfg = vars(args)
    cfg.update({"num_items": num_items, "num_items_with_pad": num_items + 1})
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print("✅ Two-Tower V3 训练完成：")
    print(os.path.join(args.out_dir, "item_emb.pt"))
    print(os.path.join(args.out_dir, "config.json"))


if __name__ == "__main__":
    main()
