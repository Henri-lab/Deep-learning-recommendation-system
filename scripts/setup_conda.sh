#!/bin/bash
# Conda环境安装脚本

set -e  # 遇到错误立即退出

echo "🚀 开始创建企业级推荐系统Conda环境..."

# 检查conda是否安装
if ! command -v conda &> /dev/null; then
    echo "❌ 错误: 未找到conda命令，请先安装Anaconda或Miniconda"
    echo "下载地址: https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

# 环境名称
ENV_NAME="enterprise-recommender"

# 检查环境是否已存在
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "⚠️  环境 '${ENV_NAME}' 已存在"
    read -p "是否要删除现有环境并重新创建? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "🗑️  删除现有环境..."
        conda env remove -n $ENV_NAME -y
    else
        echo "❌ 安装已取消"
        exit 1
    fi
fi

# 创建conda环境
echo "📦 正在创建conda环境: $ENV_NAME"
echo "这可能需要几分钟时间，请耐心等待..."

conda env create -f environment.yml

echo "✅ Conda环境创建成功!"

# 激活环境提示
echo ""
echo "📝 下一步操作:"
echo "1. 激活环境: conda activate $ENV_NAME"
echo "2. 启动基础设施: docker-compose up -d"
echo "3. 开始开发: jupyter lab"
echo ""

# 可选：自动激活环境
read -p "是否现在激活环境? (Y/n): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Nn]$ ]]; then
    echo "🔄 激活环境..."
    # 注意：在脚本中激活conda环境有限制，需要用户手动激活
    echo "请手动执行: conda activate $ENV_NAME"
fi

echo "🎉 安装完成!"