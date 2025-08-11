# 依赖库详细说明文档

## 总览
本项目是企业级推荐系统，包含70+个精心选择的依赖库，涵盖数据处理、机器学习、推荐算法、Web服务、MLOps等全栈技术。

## 分层架构依赖

### 🐍 运行时环境
```yaml
python: 3.9.23
环境名称: enterprise-recommender
包管理: conda + pip
```

---

## 📊 数据处理层 (Data Processing Layer)

### 核心数据处理
| 库名 | 版本 | 作用描述 | 使用场景 |
|------|------|----------|-----------|
| **pandas** | 2.3.1 | 结构化数据处理和分析 | 用户行为数据清洗、特征工程 |
| **numpy** | 1.26.4 | 数值计算基础库 | 矩阵运算、向量化操作 |
| **scipy** | 1.13.1 | 科学计算和统计分析 | 优化算法、统计检验 |
| **polars** | - | 高性能DataFrame处理 | 大规模数据集替代pandas |
| **pyarrow** | - | 列式存储和内存处理 | 高效数据I/O、Parquet格式 |

### 大数据处理
| 库名 | 版本 | 作用描述 | 使用场景 |
|------|------|----------|-----------|
| **pyspark** | - | 分布式大数据处理 | 海量用户数据ETL处理 |
| **dask** | - | 并行计算框架 | 超过内存的数据集处理 |

---

## 🤖 机器学习层 (Machine Learning Layer)

### 深度学习框架
| 库名 | 版本 | 作用描述 | 使用场景 |
|------|------|----------|-----------|
| **pytorch** | 2.8.0 | 深度学习主框架 | 神经网络推荐模型、embedding |
| **pytorch-lightning** | - | PyTorch高级封装 | 简化训练流程、实验管理 |
| **torchvision** | - | 计算机视觉 | 商品图像特征提取 |
| **torchaudio** | - | 音频处理 | 音频内容推荐场景 |

### 传统机器学习
| 库名 | 版本 | 作用描述 | 使用场景 |
|------|------|----------|-----------|
| **scikit-learn** | 1.6.1 | 经典机器学习算法 | 特征工程、基线模型、评估 |
| **xgboost** | - | 极限梯度提升 | CTR预测、特征重要性分析 |
| **lightgbm** | - | 轻量级梯度提升 | 快速模型训练、在线学习 |

---

## 🎯 推荐系统层 (Recommendation Layer)

### 专业推荐库
| 库名 | 版本 | 作用描述 | 核心算法 |
|------|------|----------|-----------|
| **recbole** | 1.2.1 | 综合推荐算法库 | NCF, LightGCN, SASRec等70+算法 |
| **implicit** | 0.7.2 | 隐式反馈推荐 | ALS, BPR, LMF算法 |
| **surprise** | 1.1.4 | 协同过滤评估 | SVD, NMF, KNN算法 |
| **lightfm** | 1.17 | 混合推荐模型 | 融合内容和协同过滤 |
| **faiss-cpu** | 1.11.0 | 向量相似度检索 | 高效nearest neighbor搜索 |

### 算法覆盖范围
```
协同过滤: User/Item-based CF, Matrix Factorization
内容推荐: TF-IDF, Word2Vec, BERT Embedding
深度学习: NCF, AutoRec, CDL, ConvNCF
序列推荐: GRU4Rec, SASRec, BERT4Rec
图神经网络: LightGCN, NGCF, GraphSAINT
强化学习: DRN, DEERS, LIRD
```

---

## 🌐 服务层 (Service Layer)

### Web框架
| 库名 | 版本 | 作用描述 | 使用场景 |
|------|------|----------|-----------|
| **fastapi** | 0.116.1 | 现代异步Web框架 | 推荐API服务、高性能接口 |
| **uvicorn** | 0.35.0 | ASGI应用服务器 | FastAPI应用部署运行 |
| **pydantic** | 2.11.7 | 数据验证和序列化 | API参数校验、数据模型 |
| **starlette** | 0.47.2 | 轻量级ASGI框架 | FastAPI底层依赖 |

### 数据存储
| 库名 | 版本 | 作用描述 | 使用场景 |
|------|------|----------|-----------|
| **redis-py** | - | Redis客户端 | 实时特征缓存、会话存储 |
| **psycopg2** | - | PostgreSQL连接器 | 关系型数据库操作 |

---

## 🏗️ MLOps层 (MLOps Layer)

### 实验管理
| 库名 | 版本 | 作用描述 | 使用场景 |
|------|------|----------|-----------|
| **mlflow** | - | ML生命周期管理 | 模型版本控制、实验跟踪 |
| **wandb** | - | 实验可视化平台 | 训练过程监控、超参调优 |
| **dvc** | - | 数据版本控制 | 数据集管理、实验复现 |
| **feast** | - | 特征存储系统 | 特征管理、在线serving |

### 监控告警
| 库名 | 版本 | 作用描述 | 使用场景 |
|------|------|----------|-----------|
| **prometheus-client** | - | 指标收集 | 系统监控、性能度量 |
| **tensorboard** | 2.20.0 | 可视化面板 | 模型训练监控 |

---

## 🔬 开发工具层 (Development Tools)

### 代码开发
| 库名 | 版本 | 作用描述 | 使用场景 |
|------|------|----------|-----------|
| **jupyter** | - | 交互式开发环境 | 数据探索、原型开发 |
| **jupyterlab** | 4.4.5 | 增强版Jupyter | Web IDE、团队协作 |
| **ipykernel** | - | Jupyter Python内核 | 代码执行环境 |

### 代码质量
| 库名 | 版本 | 作用描述 | 自动化程度 |
|------|------|----------|-----------|
| **black** | - | 代码格式化 | 完全自动 |
| **isort** | - | import排序 | 完全自动 |
| **flake8** | - | 代码风格检查 | 自动检测+人工修复 |
| **mypy** | - | 静态类型检查 | 自动检测+人工修复 |
| **pre-commit** | - | 提交前检查 | Git hook自动执行 |

### 测试框架
| 库名 | 版本 | 作用描述 | 测试类型 |
|------|------|----------|-----------|
| **pytest** | - | 单元测试框架 | 函数、类、模块测试 |
| **pytest-asyncio** | - | 异步测试支持 | 异步函数测试 |

---

## 📈 可视化层 (Visualization Layer)

### 图表库
| 库名 | 版本 | 作用描述 | 图表类型 |
|------|------|----------|-----------|
| **matplotlib** | 3.9.4 | 基础绘图库 | 线图、柱图、散点图 |
| **seaborn** | 0.13.2 | 统计可视化 | 热力图、分布图、相关性图 |
| **plotly** | 6.2.0 | 交互式图表 | 动态仪表板、3D可视化 |

---

## 🛠️ 工具库层 (Utility Layer)

### 系统工具
| 库名 | 版本 | 作用描述 | 使用场景 |
|------|------|----------|-----------|
| **click** | 8.1.8 | 命令行界面 | CLI工具开发 |
| **typer** | - | 现代CLI框架 | 类型提示的命令行工具 |
| **loguru** | - | 日志记录 | 结构化日志、异常跟踪 |
| **python-dotenv** | - | 环境变量管理 | 配置文件加载 |
| **tqdm** | 4.67.1 | 进度条显示 | 长时间任务进度跟踪 |

### 流处理
| 库名 | 版本 | 作用描述 | 使用场景 |
|------|------|----------|-----------|
| **kafka-python** | - | Kafka客户端 | 实时数据流处理 |

---

## 📦 底层依赖 (Core Dependencies)

### 系统级依赖
```yaml
核心库:
  - filelock: 文件锁机制
  - packaging: 包版本管理
  - six: Python2/3兼容
  - typing-extensions: 类型提示扩展
  - certifi: SSL证书验证
  - urllib3: HTTP客户端
  - requests: HTTP请求库
  - psutil: 系统资源监控

数据格式:
  - pyyaml: YAML配置文件
  - toml: TOML配置文件
  - jsonschema: JSON模式验证
  - protobuf: Protocol Buffers序列化
```

---

## 🎯 使用建议

### 开发阶段推荐组合
1. **数据探索**: pandas + matplotlib + seaborn + jupyter
2. **模型开发**: pytorch + recbole + scikit-learn
3. **模型评估**: surprise + implicit + wandb
4. **服务开发**: fastapi + pydantic + uvicorn
5. **生产部署**: mlflow + prometheus + redis

### 性能优化建议
- 大数据集: 优先使用 polars, dask, pyspark
- 向量检索: 使用 faiss-cpu 替代暴力搜索
- 实时推理: 结合 redis 缓存和 fastapi 异步处理
- 分布式训练: 使用 pytorch-lightning + ray

### 版本兼容性
- numpy 降级到 1.x 解决 surprise 兼容性问题
- pytorch 使用 CPU 版本，适合开发和轻量推理
- python 3.9 提供最佳的库兼容性支持

---

## 📚 学习资源

### 推荐系统核心资料
- RecBole 官方文档: https://recbole.io/
- Surprise 教程: https://surprise.readthedocs.io/
- 推荐系统实践: https://github.com/microsoft/recommenders

### 深度学习资源  
- PyTorch 官方教程: https://pytorch.org/tutorials/
- PyTorch Lightning: https://pytorch-lightning.readthedocs.io/

### MLOps实践
- MLflow 指南: https://mlflow.org/docs/
- DVC 教程: https://dvc.org/doc
- Feast 文档: https://feast.dev/