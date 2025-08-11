# Neural Collaborative Filtering (NCF) 实现

## 📄 论文信息
- **标题**: Neural Collaborative Filtering
- **会议**: WWW 2017
- **作者**: Xiangnan He, Lizi Liao, Hanwang Zhang, Liqiang Nie, Xia Hu, Tat-Seng Chua
- **论文链接**: https://arxiv.org/abs/1708.05031

## 🎯 论文核心思想

### 传统协同过滤的局限
- 传统矩阵分解使用**内积**建模用户-物品交互：`r_ui = p_u^T * q_i`
- 内积假设用户和物品在相同的潜在空间线性可分
- **局限性**: 无法捕捉用户-物品交互的复杂非线性关系

### NCF的创新
1. **使用神经网络替代内积**: 学习用户-物品交互的任意函数
2. **融合线性和非线性**: 结合传统MF和MLP的优势
3. **端到端学习**: 直接从隐式反馈学习

## 🏗️ 模型架构

```
输入层: User ID, Item ID
    ↓
Embedding层: 用户向量 p_u, 物品向量 q_i
    ↓           ↓
    ↓       MLP层(非线性)
    ↓           ↓
GMF层(线性) ←→ 特征融合
    ↓
预测层: Neural MF
    ↓
输出: 评分预测
```

## 📊 实验设置

### 数据集
- **MovieLens-1M**: 100万条评分数据
- **Pinterest**: 图像推荐数据
- **评估指标**: HR@10, NDCG@10

### 学习目标
1. 理解神经网络在协同过滤中的应用
2. 掌握隐式反馈推荐系统的建模方法
3. 学会使用PyTorch实现深度推荐模型
4. 体验完整的机器学习项目流程

## 🗂️ 项目结构

```
papers/ncf/
├── README.md              # 项目说明文档
├── configs/
│   └── ncf_config.yaml   # 模型配置文件
├── data/
│   ├── raw/              # 原始数据
│   ├── processed/        # 处理后数据
│   └── data_loader.py    # 数据加载器
├── models/
│   ├── ncf.py           # NCF模型实现
│   ├── gmf.py           # GMF模型实现
│   └── mlp.py           # MLP模型实现
├── notebooks/
│   ├── 01_data_exploration.ipynb    # 数据探索
│   ├── 02_model_training.ipynb      # 模型训练
│   └── 03_results_analysis.ipynb    # 结果分析
├── results/
│   ├── models/          # 训练好的模型
│   ├── logs/            # 训练日志
│   └── figures/         # 结果图表
└── train.py             # 训练脚本
```

## 🚀 快速开始

### 1. 环境激活
```bash
conda activate enterprise-recommender
cd /Volumes/fox/machine-learning/papers/ncf
```

### 2. 数据准备
```bash
# 下载MovieLens数据集
python data/data_loader.py --download
```

### 3. 模型训练
```bash
# 训练NCF模型
python train.py --config configs/ncf_config.yaml
```

### 4. 结果分析
```bash
# 启动Jupyter分析结果
jupyter lab notebooks/03_results_analysis.ipynb
```

## 📈 预期学习成果

### 技术技能
- ✅ PyTorch深度学习框架使用
- ✅ 推荐系统评估指标理解
- ✅ 神经网络模型设计和调优
- ✅ 数据处理和特征工程

### 理论理解
- ✅ 协同过滤原理和局限性
- ✅ 神经网络在推荐系统中的应用
- ✅ 隐式反馈建模方法
- ✅ 推荐系统评估方法

### 项目经验
- ✅ 完整的ML项目开发流程
- ✅ 代码组织和文档编写
- ✅ 实验设计和结果分析
- ✅ 模型部署和API开发

## 🎓 学习建议

### 阶段1: 理论理解 (1-2天)
1. 阅读论文原文，理解核心创新点
2. 学习传统协同过滤方法
3. 了解深度学习基础概念

### 阶段2: 数据探索 (1天)
1. 下载和探索MovieLens数据集
2. 理解隐式反馈数据特点
3. 进行数据可视化分析

### 阶段3: 模型实现 (2-3天)
1. 实现GMF基线模型
2. 实现MLP模型
3. 融合得到完整NCF模型

### 阶段4: 实验评估 (1-2天)
1. 设计实验对比不同模型
2. 调优超参数
3. 分析结果和模型性能

### 阶段5: 部署应用 (1天)
1. 构建推荐API服务
2. 创建简单的Web界面
3. 体验端到端推荐流程

**总计用时**: 6-9天（每天2-4小时）

## 📝 作业和练习

1. **基础练习**: 复现论文中的实验结果
2. **进阶练习**: 在其他数据集上测试模型泛化性
3. **创新练习**: 尝试模型结构的改进和优化
4. **应用练习**: 构建一个完整的电影推荐Web应用

## 🔗 学习资源

- **论文原文**: https://arxiv.org/abs/1708.05031
- **官方代码**: https://github.com/hexiangnan/neural_collaborative_filtering
- **RecBole实现**: 项目中已包含参考实现
- **PyTorch教程**: https://pytorch.org/tutorials/

准备好开始这个exciting的深度学习推荐系统之旅了吗？ 🚀