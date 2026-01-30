# Multistage Recommendation System from Scratch

> 从 0 实现电商多级推荐系统（召回 → 粗排 → 精排），并系统性优化各阶段模型与训练方式  
> 数据集：Amazon Reviews (Beauty)  
> 框架：PyTorch / Pandas / Scikit-learn  
> 设备：单卡 NVIDIA MX450（CUDA）

---

## 1. 项目背景

在工业级电商推荐系统中，通常采用 **多级推荐架构（Multi-stage Recommendation）**：

- **召回（Recall）**：从全量商品中快速筛选出候选集合
- **粗排（Pre-ranking）**：在候选集合上进行轻量排序
- **精排（Ranking）**：使用复杂模型对 Top-N 进行精准排序

本项目从 **0 开始实现完整多级推荐流程**，并围绕 **召回质量不足、前排效果不佳** 等实际问题，逐步进行模型与训练策略优化，记录每一步实验结果与改进效果。

---

## 2. 数据集与处理

- 数据集：Amazon Reviews – Beauty
- 原始交互数：≈ 198k
- 正反馈筛选：rating ≥ 4
- 最终交互数：≈ 154k
- 用户数：≈ 20k
- 商品数：≈ 12k

### 数据切分方式（按时间）
| 集合 | 说明 |
|-----|-----|
| Train | 用户历史序列（用于建模兴趣） |
| Val | 每用户 1 条（用于粗排 / 精排训练） |
| Test | 每用户 1 条（最终评估） |

---

## 3. 系统整体架构

User History
↓
[ Recall ]

Two-Tower

Popularity

ItemCF
↓ (Top1000 / Top2000)
[ Pre-rank ]

Logistic Regression
↓ (Top200)
[ Rank ]

DIN (Attention-based)
↓
Top-N

---

## 4. 召回阶段（Recall）优化过程

### 4.1 初始版本：Two-Tower（In-batch Softmax）

- 用户塔：历史商品 embedding 平均池化
- 商品塔：item embedding
- 训练目标：in-batch softmax

**效果（Test）：**

| K | HR@K |
|---|------|
| 200 | 0.1960 |
| 1000 | 0.3775 |

---

### 4.2 改进 1：加入时间权重（Recency-aware Pooling）

- 使用指数衰减对近期行为加权
- 更符合电商“短期兴趣”假设

| K | HR@K |
|---|------|
| 200 | 0.1918 |
| 1000 | 0.3461 |

> 提升有限，说明仅靠池化方式难以显著提升召回上限

---

### 4.3 改进 2：混合池化（Mean + Recency）

- 长期兴趣（Mean） + 短期兴趣（Recency）
- 可调参数 β 控制权重

| K | HR@K |
|---|------|
| 200 | **0.1980** |
| 1000 | **0.3746** |

✅ 成为当前最稳定的召回基线

---

### 4.4 多路召回融合（Popularity + ItemCF）

- 热门召回：补齐长尾冷启动
- ItemCF：基于共现相似度
- Union 后作为召回候选池（Top2000）

> **注意**：ItemCF 主要用于扩容候选池，而非直接提升 Top-K 命中

---

### 4.5 尝试：BPR + Hard Negative（失败实验）

- 使用 BPR Pairwise Loss
- Hard Negative 直接来自 ItemCF 相似商品

| K | HR@K |
|---|------|
| 200 | 0.1220 |
| 1000 | 0.2438 |

❌ 性能显著下降  
**原因分析**：
- ItemCF 相似商品并不一定是“对用户难”的负样本
- 过强 hard negative 破坏 embedding 空间结构

---

### 4.6 改进方向（进行中）

- 混合负采样（Random + User-level Hard Neg）
- 多负样本 BPR（K=5）
- Model-based Hard Negative（候选池高分但未点击）

> 该方向作为后续优化工作持续进行

---

## 5. 粗排阶段（Pre-rank）

### 模型
- Logistic Regression
- 特征：
  - 召回打分
  - item popularity
  - user activity

### 训练方式
- 每用户：1 正样本 + 30 负样本（从候选池采样）

### 效果对比（Test）

| K | Recall Top200 | Pre-rank Top200 |
|---|---|---|
| HR@20 | 0.0592 | **0.0722** |
| HR@50 | 0.1028 | **0.1193** |
| HR@100 | 0.1460 | **0.1609** |

✅ 粗排显著提升前排质量

---

## 6. 精排阶段（DIN）

### 模型
- DIN（Deep Interest Network）
- Attention 建模用户历史与候选商品关系
- 融合粗排打分作为数值特征

### 训练设置
- 正样本：val item
- 负样本：从粗排 Top200 采样
- Loss：BCE

### 效果对比（Test）

| K | Pre-rank | DIN |
|---|---|---|
| HR@20 | 0.0722 | **0.0898** |
| NDCG@20 | 0.0293 | **0.0396** |
| HR@50 | 0.1193 | **0.1376** |
| NDCG@50 | 0.0386 | **0.0491** |

✅ DIN 显著提升前排排序质量（尤其 NDCG）

---

## 7. 总结

- 从 0 实现完整 **电商多级推荐系统**
- 每一阶段都有 **可量化的增益**
- 系统性分析了：
  - 召回上限瓶颈
  - Hard Negative 的利弊
  - 候选规模与排序能力的 trade-off

---

## 8. 后续优化方向

- Model-based Hard Negative（召回训练）
- 扩大精排候选规模（Top200 → Top500）
- 引入曝光日志模拟真实负反馈
- 多任务学习（CTR + CVR）

---

## 9. 运行环境

- Ubuntu 20.04
- Python 3.9
- PyTorch 2.x
- CUDA 12.x
- GPU: NVIDIA MX450
