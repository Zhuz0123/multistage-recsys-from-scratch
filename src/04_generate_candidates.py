import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch


def build_user_hist(train_df: pd.DataFrame, max_seq_len: int):
    """从训练集构造每个用户的历史序列和正样本物品集合（item_id 已是原始 0..N-1，这里会 +1 给 padding 让位）"""
    # 步骤1：按用户+时间戳稳定排序（保证行为时序和训练阶段一致）
    train_df = train_df.sort_values(["user", "ts"], kind="mergesort")
    user2hist = defaultdict(list)
    user2posset = defaultdict(set)

    # 步骤2：遍历数据，构建序列和正样本集合
    for u, it in zip(train_df["user"].to_numpy(), train_df["item"].to_numpy()):
        u = int(u)
        it = int(it)
        user2hist[u].append(it + 1)      # +1：padding=0
        user2posset[u].add(it + 1)

    # 步骤3：截断过长序列（只保留最近max_seq_len个行为，和训练阶段对齐）
    for u in list(user2hist.keys()):
        if len(user2hist[u]) > max_seq_len:
            user2hist[u] = user2hist[u][-max_seq_len:]

    return user2hist, user2posset


def mean_pool_user(item_emb: torch.Tensor, hist: list[int]) -> torch.Tensor:
    """对用户历史 item embedding 做 mean pooling 得到 user embedding"""
    # hist 里都是 >=1 的 item_id
    idx = torch.tensor(hist, dtype=torch.long, device=item_emb.device) # [L]
    emb = item_emb.index_select(0, idx)  # [L, D]
    return emb.mean(dim=0)               # [D]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--test_path", type=str, required=True, help="用于确定需要生成候选的用户集合")
    parser.add_argument("--item_emb_path", type=str, required=True)
    parser.add_argument("--out_path", type=str, required=True)
    parser.add_argument("--topk", type=int, default=1000)
    parser.add_argument("--max_seq_len", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--score_batch_items", type=int, default=4096, help="分块算分，避免一次性占用太多显存")
    args = parser.parse_args()

    train = pd.read_parquet(args.train_path)
    test = pd.read_parquet(args.test_path)

    users = sorted(test["user"].unique().tolist())
    print(f"需要生成候选的用户数: {len(users):,}")

    # 读取 item embedding（含 padding 行0）
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    item_emb = torch.load(args.item_emb_path, map_location=device)
    item_emb = item_emb.to(device)
    num_items_with_pad, dim = item_emb.shape
    print(f"item_emb: {num_items_with_pad} x {dim} (包含padding=0)")

    user2hist, user2posset = build_user_hist(train, args.max_seq_len) #用于生成用户向量 & 过滤已交互物品

    # 只对真实商品（1..num_items）做检索，0是padding
    real_item_emb = item_emb[1:]                 # [num_items, D]
    num_items = real_item_emb.size(0)

    results = []
    topk = min(args.topk, num_items)

    # 为了显存稳：对 item 维度分块算分
    block = args.score_batch_items

    #遍历用户 + 过滤无历史行为的用户
    for idx_u, u in enumerate(users):
        hist = user2hist.get(u, [])
        if len(hist) == 0:
            continue
        
        #生成用户向量（均值池化）
        u_emb = mean_pool_user(item_emb, hist)   # [D]
        u_emb = u_emb.view(1, -1)                # [1, D]，将一维用户向量转为二维（[1,D]），方便后续和物品矩阵做矩阵乘法。

        # 分块计算 scores
        scores_all = []
        for s in range(0, num_items, block):
            e = min(s + block, num_items)
            part = real_item_emb[s:e]            # [b, D]
            scores = (u_emb @ part.t()).squeeze(0)  # [b]
            scores_all.append(scores)
        scores = torch.cat(scores_all, dim=0)    # [num_items]

        # mask 掉训练集中出现过的 item
        pos = user2posset.get(u, set())
        if pos:
            # pos 是 +1 后的 id，转换成 real_item_emb 的下标（-1）
            pos_idx = torch.tensor([p - 1 for p in pos], device=device, dtype=torch.long)
            scores.index_fill_(0, pos_idx, -1e9)    #将已交互物品的相似度得分置为 - 1e9（极小值），这样 TopK 排序时绝对不会被选中，实现 “去重”

        # 取 TopK 并整理结果
        top_scores, top_idx = torch.topk(scores, k=topk, largest=True) #取分数最高的 TopK
        # top_idx 是 0..num_items-1，对应真实 item_id = top_idx + 1（因为我们切掉了 padding）
        # 但我们最终输出希望回到原始 item id（0..num_items-1），所以输出 top_idx 即可（对应原始 item）
        for r, (it0, sc) in enumerate(zip(top_idx.tolist(), top_scores.tolist()), start=1):
            results.append((u, int(it0), float(sc), r)) #用户 ID - 推荐物品 ID - 分数 - 排名

        if (idx_u + 1) % 2000 == 0:
            print(f"已处理用户: {idx_u+1:,}/{len(users):,}")

    out_df = pd.DataFrame(results, columns=["user", "item", "score", "rank"])
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    out_df.to_parquet(args.out_path, index=False)
    print(f"✅ 已输出候选: {args.out_path}")
    print(out_df.head())


if __name__ == "__main__":
    main()
