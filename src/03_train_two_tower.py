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


class SeqNextItemDataset(Dataset):
    """
    构造“历史序列 -> 下一个商品”的训练样本
    - 输入：train.parquet (user,item,ts)，要求同一用户已按时间排序
    - 输出：hist_seq(定长，padding=0)、seq_len、target_item
    注意：这里 item id 需要预留 padding=0，所以我们会把真实 item_id 全部 +1
    """
    def __init__(self, train_df: pd.DataFrame, num_items: int, max_seq_len: int, max_steps_per_user: int, seed: int):
        self.max_seq_len = max_seq_len
        self.rng = random.Random(seed)

        # 按时间排序用户行为序列，itemid从0开始，需要+1给padding让位
        train_df = train_df.sort_values(["user", "ts"], kind="mergesort")
        user2items = defaultdict(list)
        for u, i in zip(train_df["user"].to_numpy(), train_df["item"].to_numpy()):
            user2items[int(u)].append(int(i) + 1)  # +1 给 padding 让位（padding=0）

        # 生成样本列表：(hist_list, target)
        samples = []
        for u, seq in user2items.items():
            # 至少需要2个行为才能生成1个样本（1个历史+1个目标）
            if len(seq) < 2:
                continue
            # 生成所有可能的预测步：seq=[a,b,c,d,e] → steps=[1,2,3,4]（对应target是b,c,d,e）
            steps = list(range(1, len(seq)))  # target index从1开始（因为hist是seq[:t]）

            # 加速训练：每个用户只取最后max_steps_per_user个预测步（最近的行为更有价值）
            if max_steps_per_user > 0 and len(steps) > max_steps_per_user:
                steps = steps[-max_steps_per_user:]

            for t in steps:
                hist = seq[:t]  # 历史序列：前t个元素（到target的前一个行为）
                target = seq[t] # 目标物品：第t个元素
                samples.append((hist, target))
        #保存样本 + 更新物品总数
        self.samples = samples
        self.num_items_with_pad = num_items + 1  # 因为 item_id +1

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        hist, target = self.samples[idx]

        # 截断：只保留最近的max_seq_len个行为（过长序列无意义，且模型输入维度固定）
        hist = hist[-self.max_seq_len:]
        seq_len = len(hist) # 序列真实长度（用于模型中mask padding部分）

        # padding到max_seq_len（右padding，补0）
        x = np.zeros(self.max_seq_len, dtype=np.int64)
        x[:seq_len] = np.array(hist, dtype=np.int64)
        return x, np.int64(seq_len), np.int64(target)


class TwoTower(nn.Module):
    """
    最简双塔：为了简化，用户向量不是单独一个 embedding 表，而是推理时由历史序列聚合得到，这符合“双塔用户侧由行为生成向量”的思路。
    - item embedding：Embedding(item_id)
    - user embedding：对历史 item embedding 做 mean pooling（可替换为 attention）
    """
    def __init__(self, num_items_with_pad: int, dim: int):
        #初始化物品 Embedding 层
        super().__init__()
        #padding 值（0）的 Embedding 向量为固定全0，且不参与梯度更新（避免 padding 部分干扰模型训练）
        self.item_emb = nn.Embedding(num_items_with_pad, dim, padding_idx=0)
        #Embedding 权重初始化用正态分布
        nn.init.normal_(self.item_emb.weight, std=0.01)

    def encode_user(self, hist_seq, seq_len):
        #用户塔，计算用户行为序列的平均嵌入向量
        # hist_seq: [B, L]，B=batch size，L=max_seq_len（定长序列）
        emb = self.item_emb(hist_seq)  # [B, L, D]
        # 生成mask：过滤padding部分（0），只计算真实行为的Embedding
        mask = (hist_seq != 0).float().unsqueeze(-1)  # [B, L, 1]
        emb_sum = (emb * mask).sum(dim=1)  # [B, D]
        # 序列真实长度，至少为1，避免除0
        denom = seq_len.clamp_min(1).unsqueeze(1).float()  # [B,1]
        u = emb_sum / denom
        return u  # [B, D]

    def encode_item(self, item_id):
        return self.item_emb(item_id)  # [B, D]


def inbatch_softmax_loss(u, v):
    """
    In-batch negatives：计算用户 - 物品相似度矩阵 → 生成对角线标签 → 交叉熵损失惩罚非正例的高相似度；
    logits = u @ v^T，目标是对角线为正样本，同一个批次内的其他样本当作负样本，u[i] 对应 v[i]，用户 i 交互过的物品i
    """
    logits = u @ v.t()  # [B,B]，相似度矩阵，logits[i][j]为用户i和物品j的点积相似度
    labels = torch.arange(logits.size(0), device=logits.device) # 生成标签
    return nn.CrossEntropyLoss()(logits, labels) # 计算交叉熵损失


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--max_seq_len", type=int, default=50)
    parser.add_argument("--max_steps_per_user", type=int, default=20, help="每个用户最多生成多少条训练样本（加速用）")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 固定随机种子，保证实验可复现
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    #读取数据并统计物品数量
    train = pd.read_parquet(args.train_path)
    num_items = int(train["item"].max()) + 1
    print(f"num_items={num_items:,}  train_interactions={len(train):,}")

    #原始交互数据转化为 “定长历史序列 + 序列长度 + 目标物品” 的训练集
    ds = SeqNextItemDataset(
        train_df=train,
        num_items=num_items,
        max_seq_len=args.max_seq_len,
        max_steps_per_user=args.max_steps_per_user,
        seed=args.seed,
    )
    print(f"训练样本数(samples)={len(ds):,}")

    #DataLoader 构建（批量加载训练样本）
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model = TwoTower(num_items_with_pad=num_items + 1, dim=args.dim).to(device)

    #Adam优化器，自适应学习率，收敛快；学习率序列推荐中常用 1e-3~5e-3；权重衰减（L2 正则化），防止模型过拟合（推荐系统中值不宜太大，否则会压制 Embedding 的表达能力）。
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    model.train()
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        n = 0
        for hist, seqlen, target in dl:
            hist = hist.to(device, non_blocking=True)
            seqlen = seqlen.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            #前向传播 + 批内softmax损失计算
            u = model.encode_user(hist, seqlen)      # [B,D]
            v = model.encode_item(target)            # [B,D]
            loss = inbatch_softmax_loss(u, v)

            #反向传播 + 参数更新
            opt.zero_grad() #清空上一轮梯度
            loss.backward() #反向传播计算梯度
            opt.step()      #用 Adam 优化器更新模型参数（物品 Embedding 的权重）

            total += float(loss.item()) #loss.item()：取出张量的标量值（避免计算图占用显存）；
            n += 1

        print(f"Epoch {epoch:02d}/{args.epochs}  loss={total/max(1,n):.6f}")

    # 保存 item embedding（包含 padding=0）
    item_emb = model.item_emb.weight.detach().cpu()  # [num_items+1, D]
    torch.save(item_emb, os.path.join(args.out_dir, "item_emb.pt"))

    # 保存配置
    cfg = vars(args)
    cfg.update({"num_items": num_items, "num_items_with_pad": num_items + 1})
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print("✅ Two-Tower 训练完成：")
    print(os.path.join(args.out_dir, "item_emb.pt"))
    print(os.path.join(args.out_dir, "config.json"))


if __name__ == "__main__":
    main()
