import argparse
import os
import pandas as pd


def leave_one_out_split(df: pd.DataFrame):
    """
    按用户时间排序：
    - 最后一条做 test
    - 倒数第二条做 val
    - 其余做 train
    """
    df = df.sort_values(["user", "ts"], kind="mergesort").reset_index(drop=True)

    # 每个用户内的序号（从0开始）
    df["idx_in_user"] = df.groupby("user").cumcount()
    # 每个用户的交互总数
    df["cnt"] = df.groupby("user")["item"].transform("count")

    test = df[df["idx_in_user"] == df["cnt"] - 1][["user", "item", "ts"]].copy()
    val = df[df["idx_in_user"] == df["cnt"] - 2][["user", "item", "ts"]].copy()
    train = df[df["idx_in_user"] < df["cnt"] - 2][["user", "item", "ts"]].copy()

    return train, val, test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_path", type=str, required=True, help="interactions.parquet 路径")
    parser.add_argument("--out_dir", type=str, required=True, help="输出目录")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[读取] {args.in_path}")
    df = pd.read_parquet(args.in_path)

    # 去掉缺失值并转换数据类型
    df = df.dropna().copy()
    df["user"] = df["user"].astype("int32")
    df["item"] = df["item"].astype("int32")
    df["ts"] = df["ts"].astype("int64")

    # 过滤交互数过少的用户（理论上 5-core 已经保证，但这里再稳一下），筛选出交互次数≥3 的用户
    user_cnt = df.groupby("user")["item"].count()
    keep_users = user_cnt[user_cnt >= 3].index  # 至少3条才能切出 train/val/test
    df = df[df["user"].isin(keep_users)].copy()

    print(f"用户数(过滤后): {df['user'].nunique():,} | 交互数: {len(df):,}")

    train, val, test = leave_one_out_split(df)

    out_train = os.path.join(args.out_dir, "train.parquet")
    out_val = os.path.join(args.out_dir, "val.parquet")
    out_test = os.path.join(args.out_dir, "test.parquet")

    train.to_parquet(out_train, index=False)
    val.to_parquet(out_val, index=False)
    test.to_parquet(out_test, index=False)

    print("✅ 切分完成：")
    print(f"train: {len(train):,}  val: {len(val):,}  test: {len(test):,}")
    print(f"输出: {out_train}")
    print(f"输出: {out_val}")
    print(f"输出: {out_test}")

    # 简单 sanity check：val/test 每个用户应各 1 条
    v = val.groupby("user").size().describe()
    t = test.groupby("user").size().describe()
    print("val 每用户条数分布：")
    print(v)
    print("test 每用户条数分布：")
    print(t)


if __name__ == "__main__":
    main()
