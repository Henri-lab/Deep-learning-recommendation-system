"""
推荐系统配置管理
"""
from pathlib import Path
from typing import Dict, Any
import os
from pydantic import BaseSettings


class Settings(BaseSettings):
    """应用配置"""
    
    # 基础配置
    app_name: str = "Enterprise Recommender"
    debug: bool = False
    log_level: str = "INFO"
    
    # 数据库配置
    database_url: str = "postgresql://user:password@localhost:5432/recommender"
    redis_url: str = "redis://localhost:6379/0"
    
    # Kafka配置
    kafka_bootstrap_servers: str = "localhost:9092"
    
    # MLflow配置
    mlflow_tracking_uri: str = "http://localhost:5000"
    
    # 数据路径
    data_path: Path = Path("./data")
    processed_data_path: Path = Path("./data/processed")
    feature_store_path: Path = Path("./data/features")
    model_registry_path: Path = Path("./models")
    
    # 模型配置
    batch_size: int = 1024
    embedding_dim: int = 64
    learning_rate: float = 0.001
    epochs: int = 100
    
    # API配置
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    
    # Spark配置
    spark_master: str = "local[*]"
    spark_driver_memory: str = "4g"
    spark_executor_memory: str = "4g"
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# 算法配置
ALGORITHM_CONFIG = {
    "collaborative_filtering": {
        "factors": 50,
        "regularization": 0.01,
        "iterations": 15,
        "alpha": 1.0
    },
    "neural_cf": {
        "embedding_size": 64,
        "hidden_layers": [128, 64, 32],
        "dropout": 0.2,
        "learning_rate": 0.001
    },
    "deep_fm": {
        "embedding_size": 10,
        "hidden_units": [400, 400, 400],
        "dropout_deep": [0.5, 0.5, 0.5],
        "dropout_fm": [1.0, 1.0],
        "batch_norm": True
    },
    "wide_deep": {
        "deep_layers": [100, 50, 25],
        "dropout_deep": 0.5,
        "batch_norm": True,
        "learning_rate": 0.001
    }
}

# 特征配置
FEATURE_CONFIG = {
    "user_features": [
        "age", "gender", "occupation", "location",
        "signup_days", "total_orders", "avg_rating"
    ],
    "item_features": [
        "category", "brand", "price", "rating", 
        "review_count", "publish_date", "popularity"
    ],
    "context_features": [
        "hour_of_day", "day_of_week", "season",
        "device_type", "channel"
    ],
    "interaction_features": [
        "user_item_rating", "user_category_freq",
        "item_user_freq", "recency"
    ]
}

# 获取配置实例
settings = Settings()