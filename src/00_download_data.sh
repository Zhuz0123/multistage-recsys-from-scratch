#!/usr/bin/env bash
set -e

# ================================
# Amazon Beauty 5-core 数据下载脚本
# 输出：
#   data/raw/reviews_Beauty_5.json
# ================================

mkdir -p data/raw
cd data/raw

# Beauty 5-core reviews
wget -c http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz
gzip -df reviews_Beauty_5.json.gz

cd ../../
echo "Done. File at data/raw/reviews_Beauty_5.json"
