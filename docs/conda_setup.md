# Conda环境管理指南

## 快速安装

### 自动化安装
```bash
./scripts/setup_conda.sh
```

### 手动安装步骤
```bash
# 1. 创建环境
conda env create -f environment.yml

# 2. 激活环境  
conda activate enterprise-recommender

# 3. 验证安装
python -c "import torch, pandas, sklearn; print('✅ 核心依赖安装成功')"
```

## 环境特性

### 核心依赖版本
- **Python 3.9** - 稳定兼容版本
- **PyTorch 2.1** - CPU版本，支持深度学习
- **Pandas 2.0** - 数据处理核心库
- **Scikit-learn 1.3** - 传统机器学习
- **PySpark 3.5** - 大数据处理

### 推荐系统专用库
- **RecBole** - 统一推荐算法框架
- **Implicit** - 协同过滤算法
- **Faiss** - 高效向量检索
- **LightFM** - 混合推荐模型

### 开发工具
- **Jupyter Lab** - 交互式开发环境
- **Black + isort** - 代码格式化
- **Pytest** - 单元测试框架
- **MLflow** - 实验跟踪和模型管理

## 环境管理命令

```bash
# 查看环境列表
conda env list

# 激活环境
conda activate enterprise-recommender

# 退出环境  
conda deactivate

# 更新环境
conda env update -f environment.yml

# 删除环境
conda env remove -n enterprise-recommender

# 导出环境
conda env export > environment_backup.yml
```

## 常见问题

### Q1: conda命令未找到
```bash
# 下载并安装Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-x86_64.sh
bash Miniconda3-latest-MacOSX-x86_64.sh
```

### Q2: 环境创建失败
```bash
# 清理conda缓存
conda clean --all

# 使用mamba加速安装（可选）
conda install mamba -n base -c conda-forge
mamba env create -f environment.yml
```

### Q3: 依赖冲突
某些推荐系统专用库只能通过pip安装，已在environment.yml中配置了混合安装方式。

## 性能优化

### 设置conda镜像源
```bash
# 添加清华源
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/pro
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/msys2

# 设置显示频道URLs
conda config --set show_channel_urls yes
```