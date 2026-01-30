import argparse
import json
import os
import pickle
from collections import Counter

import pandas as pd


def read_json_lines(path: str) -> pd.DataFrame:
    """逐行读取 JSON Lines，返回 DataFrame（字段尽量少，节省内存）"""
    users, items, ratings, ts_list = [], [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            # 解析当前行的JSON字符串，转换成Python字典对象
            obj = json.loads(line)
            # 提取用户ID（reviewerID），缺失则返回None
            users.append(obj.get("reviewerID"))
            # 提取商品ID（asin），缺失则返回None
            items.append(obj.get("asin"))
             # 提取评分（overall），缺失则默认0.0，且强制转成浮点数
            ratings.append(float(obj.get("overall", 0.0)))
            # 提取时间戳（unixReviewTime），缺失则默认0，且强制转成整数
            ts_list.append(int(obj.get("unixReviewTime", 0)))
    df = pd.DataFrame(
        {"user_raw": users, "item_raw": items, "rating": ratings, "ts": ts_list}
    )
    return df


def keep_top_n(df: pd.DataFrame, col: str, n: int) -> pd.DataFrame:
    """保留某列出现次数最多的 Top-N（用于控规模）"""
    if n <= 0:
        return df
    top_keys = df[col].value_counts().head(n).index
    return df[df[col].isin(top_keys)].copy()


def remap_ids(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """把 user/item 映射为连续整数 id"""
    # 1. 提取所有唯一的原始用户和商品ID，转成列表（去重）
    user_uniques = df["user_raw"].unique().tolist()
    item_uniques = df["item_raw"].unique().tolist()

    # 2. 生成映射字典：原始ID → 连续整数ID（从0开始）
    # 比如 user_uniques = ["user123", "user789"] → user2id = {"user123":0, "user789":1}
    user2id = {u: i for i, u in enumerate(user_uniques)}
    item2id = {it: i for i, it in enumerate(item_uniques)}

    # 3. 替换原始ID为映射后的整数ID，并强制指定int32类型（节省内存）
    # map(user2id)：把每个user_raw值替换成对应的整数ID
    # astype("int32")：将列类型转为32位整数（默认是int64，内存占用减半）
    df["user"] = df["user_raw"].map(user2id).astype("int32")
    df["item"] = df["item_raw"].map(item2id).astype("int32")

    # 4. 只保留需要的三列，生成新的DataFrame（剔除user_raw/item_raw/rating等冗余列）
    # copy()：避免后续操作修改原DataFrame（防止视图/副本问题）
    df = df[["user", "item", "ts"]].copy()
    return df, user2id, item2id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_json", type=str, required=True, help="原始 reviews_*.json")
    parser.add_argument("--out_dir", type=str, required=True, help="输出目录")
    parser.add_argument("--min_rating", type=float, default=4.0, help="保留评分>=该值的交互")
    parser.add_argument("--max_users", type=int, default=0, help="保留最活跃的Top用户数，0表示不限制")
    parser.add_argument("--max_items", type=int, default=0, help="保留最活跃的Top商品数，0表示不限制")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[1/4] 读取数据: {args.in_json}")
    df = read_json_lines(args.in_json)
    print(f"原始记录数: {len(df):,}")

    print(f"[2/4] 过滤评分 >= {args.min_rating}")
    df = df[df["rating"] >= args.min_rating].copy()
    print(f"过滤后记录数: {len(df):,}")

    # 控规模：先按用户截断，再按商品截断（顺序可调整）
    if args.max_users > 0:
        print(f"[可选] 保留最活跃 Top{args.max_users} 用户")
        df = keep_top_n(df, "user_raw", args.max_users)
        print(f"截断后记录数: {len(df):,}")

    if args.max_items > 0:
        print(f"[可选] 保留最活跃 Top{args.max_items} 商品")
        df = keep_top_n(df, "item_raw", args.max_items)
        print(f"截断后记录数: {len(df):,}")

    print("[3/4] 排序并映射 id")
    df = df.sort_values(["user_raw", "ts"], kind="mergesort").reset_index(drop=True)
    df, user2id, item2id = remap_ids(df)

    # 拼接交互数据文件的完整路径（out_dir是命令行传入的输出目录）
    out_inter = os.path.join(args.out_dir, "interactions.parquet")
    # 拼接ID映射字典文件的完整路径
    out_maps = os.path.join(args.out_dir, "id_maps.pkl")

    print("[4/4] 保存结果")
    df.to_parquet(out_inter, index=False)
    with open(out_maps, "wb") as f:
        pickle.dump({"user2id": user2id, "item2id": item2id}, f)

    # 简要统计
    n_users = df["user"].nunique()
    n_items = df["item"].nunique()
    print(f"✅ 输出: {out_inter}")
    print(f"✅ 输出: {out_maps}")
    print(f"用户数: {n_users:,} | 商品数: {n_items:,} | 交互数: {len(df):,}")
    print("示例(前5行):")
    print(df.head())


if __name__ == "__main__":
    main()
