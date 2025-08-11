# 企业级推荐系统项目

> 📖 **[点击查看详细项目概览](./项目概览.md)** - 了解项目运行思路、学习路径和预期成果

## 项目概述
这是一个企业级推荐系统，支持海量数据处理、实时推理和多种推荐算法。

## 技术架构

### 数据处理层
- **Apache Spark** - 分布式大数据处理
- **Apache Kafka** - 实时数据流处理  
- **Apache Airflow** - 数据管道编排
- **Delta Lake** - 数据湖存储

### 推荐算法层
- **PyTorch** - 深度学习模型
- **RecBole** - 推荐算法库
- **Faiss** - 向量相似度检索
- **Redis** - 实时特征缓存

### 服务层  
- **FastAPI** - 推理服务API
- **MLflow** - 模型管理
- **Prometheus/Grafana** - 监控告警

## 项目结构

```
├── data/                   # 数据存储
│   ├── raw/               # 原始数据
│   ├── processed/         # 处理后数据
│   └── features/          # 特征数据
├── src/                   # 源代码
│   ├── data/              # 数据处理
│   ├── features/          # 特征工程
│   ├── models/            # 推荐模型
│   ├── serving/           # 推理服务
│   └── utils/             # 工具函数
├── configs/               # 配置文件
├── notebooks/             # Jupyter笔记本
├── tests/                 # 测试代码
├── docker/                # Docker配置
└── deployment/            # 部署配置
```

## 推荐算法支持
- 协同过滤 (Collaborative Filtering)
- 深度学习推荐 (Deep Learning)
- 图神经网络 (Graph Neural Networks)
- 多任务学习 (Multi-task Learning)
- 强化学习推荐 (Reinforcement Learning)

## 快速开始

### 1. 环境安装 (Conda)

**方法一：自动安装脚本**
```bash
./scripts/setup_conda.sh
```

**方法二：手动创建环境**
```bash
# 创建conda环境
conda env create -f environment.yml

# 激活环境
conda activate enterprise-recommender
```

### 2. 启动基础设施
```bash
# 启动数据库、缓存、消息队列等服务
docker-compose up -d

# 检查服务状态
docker-compose ps
```

### 3. 开始开发
```bash
# 启动Jupyter Lab进行数据分析
jupyter lab

# 或者直接运行Python脚本
python src/data/processors.py
```

## 依赖库详细说明

### 🐍 核心环境
- **Python 3.9** - 推荐系统核心运行环境，兼容性最佳

### 📊 数据处理核心库
- **pandas** - DataFrame数据处理和分析，用户行为数据清洗
- **numpy** - 数值计算基础库，矩阵运算和数学计算
- **polars** - 高性能DataFrame库，替代pandas处理大数据
- **pyarrow** - 列式存储格式，Apache Arrow Python接口
- **scipy** - 科学计算库，统计分析和优化算法

### 🤖 机器学习核心
- **scikit-learn** - 经典机器学习算法库，特征工程和基础模型
- **pytorch** - 深度学习框架，神经网络推荐模型
- **pytorch-lightning** - PyTorch高级封装，简化训练流程
- **torchvision** - 计算机视觉库，图像特征提取
- **torchaudio** - 音频处理库，多媒体推荐场景

### 🎯 推荐系统专用库
- **recbole** - 推荐系统算法库，集成多种经典和前沿算法
- **implicit** - 隐式反馈推荐算法，处理用户行为数据
- **surprise** - 推荐系统评估库，协同过滤算法实现
- **lightfm** - 混合推荐算法，融合内容和协同过滤
- **faiss-cpu** - 向量相似度检索，高效nearest neighbor搜索

### 🚀 梯度提升算法
- **xgboost** - 极限梯度提升，特征重要性分析和排序
- **lightgbm** - 轻量级梯度提升，快速模型训练

### 💾 大数据处理
- **pyspark** - Apache Spark Python接口，分布式大数据处理
- **dask** - 并行计算库，扩展pandas到大数据集

### 🗃️ 数据存储
- **redis-py** - Redis Python客户端，实时特征缓存
- **psycopg2** - PostgreSQL数据库连接器

### 🌐 Web服务
- **fastapi** - 现代Web框架，构建推荐API服务
- **uvicorn** - ASGI服务器，FastAPI应用部署
- **pydantic** - 数据验证库，API参数校验

### 🔬 开发工具
- **jupyter** - 交互式开发环境，数据探索和原型开发
- **jupyterlab** - Jupyter升级版，增强的Web IDE
- **ipykernel** - Jupyter内核，Python代码执行
- **black** - Python代码格式化工具
- **isort** - import语句排序工具
- **flake8** - 代码风格检查工具
- **mypy** - 静态类型检查工具
- **pytest** - 单元测试框架
- **pytest-asyncio** - 异步代码测试支持

### 🛠️ 系统工具
- **click** - 命令行界面构建库
- **loguru** - 现代化日志记录库
- **python-dotenv** - 环境变量管理
- **typer** - 现代CLI应用构建框架

### 📈 可视化
- **matplotlib** - 基础绘图库，数据可视化
- **seaborn** - 统计可视化库，美观的图表样式
- **plotly** - 交互式图表库，动态可视化展示

### 🏗️ MLOps工具
- **mlflow** - 机器学习生命周期管理，模型版本控制
- **dvc** - 数据版本控制，实验管理和复现
- **wandb** - 实验跟踪和可视化平台
- **feast** - 特征存储系统，特征管理和服务

### 🔄 流处理
- **kafka-python** - Apache Kafka Python客户端，实时数据流处理

### 📊 监控
- **prometheus-client** - Prometheus监控指标收集

### 🔧 预提交钩子
- **pre-commit** - 代码提交前自动检查和格式化

## 环境配置状态
✅ **enterprise-recommender** - 项目专用环境已配置完成  
✅ 所有依赖库已安装并验证通过  
✅ 兼容性问题已解决（numpy版本降级到1.x）  

## 快速启动命令
```bash
# 激活环境
conda activate enterprise-recommender

# 启动开发环境
jupyter lab

# 验证环境
python -c "import recbole, surprise, lightfm, implicit, faiss, fastapi; print('✅ 环境正常')"
```