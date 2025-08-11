"""
数据处理基础类
支持大规模数据的批处理和流处理
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import pandas as pd
import polars as pl
from pyspark.sql import SparkSession, DataFrame as SparkDataFrame
from configs.config import settings
import logging

logger = logging.getLogger(__name__)


class DataProcessor(ABC):
    """数据处理器抽象基类"""
    
    @abstractmethod
    def process(self, data: Any) -> Any:
        """处理数据"""
        pass


class SparkDataProcessor(DataProcessor):
    """基于Spark的大数据处理器"""
    
    def __init__(self):
        self.spark = self._create_spark_session()
    
    def _create_spark_session(self) -> SparkSession:
        """创建Spark会话"""
        return SparkSession.builder \
            .appName("RecommenderSystem") \
            .master(settings.spark_master) \
            .config("spark.driver.memory", settings.spark_driver_memory) \
            .config("spark.executor.memory", settings.spark_executor_memory) \
            .config("spark.sql.adaptive.enabled", "true") \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
            .getOrCreate()
    
    def read_parquet(self, path: str) -> SparkDataFrame:
        """读取Parquet文件"""
        logger.info(f"Reading parquet from {path}")
        return self.spark.read.parquet(path)
    
    def write_parquet(self, df: SparkDataFrame, path: str, mode: str = "overwrite"):
        """写入Parquet文件"""
        logger.info(f"Writing parquet to {path}")
        df.write.mode(mode).parquet(path)
    
    def process_user_interactions(self, interactions_df: SparkDataFrame) -> SparkDataFrame:
        """处理用户交互数据"""
        logger.info("Processing user interactions")
        
        # 数据清洗
        cleaned_df = interactions_df.filter(
            (interactions_df.user_id.isNotNull()) & 
            (interactions_df.item_id.isNotNull()) &
            (interactions_df.rating >= 1) & 
            (interactions_df.rating <= 5)
        )
        
        # 添加时间特征
        from pyspark.sql.functions import col, hour, dayofweek, month
        
        processed_df = cleaned_df.withColumn("hour", hour(col("timestamp"))) \
                                .withColumn("day_of_week", dayofweek(col("timestamp"))) \
                                .withColumn("month", month(col("timestamp")))
        
        return processed_df
    
    def aggregate_user_features(self, interactions_df: SparkDataFrame) -> SparkDataFrame:
        """聚合用户特征"""
        from pyspark.sql.functions import count, avg, max, min, stddev
        
        user_stats = interactions_df.groupBy("user_id").agg(
            count("*").alias("interaction_count"),
            avg("rating").alias("avg_rating"),
            max("timestamp").alias("last_interaction"),
            min("timestamp").alias("first_interaction"),
            stddev("rating").alias("rating_std")
        )
        
        return user_stats


class PolarsDataProcessor(DataProcessor):
    """基于Polars的高性能数据处理器"""
    
    def process(self, data_path: str) -> pl.DataFrame:
        """使用Polars处理数据"""
        logger.info(f"Processing data with Polars from {data_path}")
        
        # 读取数据
        df = pl.read_parquet(data_path)
        
        # 数据处理
        processed_df = df.with_columns([
            # 时间特征
            pl.col("timestamp").dt.hour().alias("hour"),
            pl.col("timestamp").dt.weekday().alias("weekday"),
            pl.col("timestamp").dt.month().alias("month"),
            
            # 用户活跃度
            pl.col("user_id").count().over("user_id").alias("user_activity"),
            
            # 物品流行度  
            pl.col("item_id").count().over("item_id").alias("item_popularity")
        ])
        
        return processed_df


class StreamDataProcessor:
    """实时数据流处理器"""
    
    def __init__(self, kafka_config: Dict[str, Any]):
        self.kafka_config = kafka_config
    
    def process_stream(self, topic: str):
        """处理Kafka数据流"""
        from kafka import KafkaConsumer
        import json
        
        consumer = KafkaConsumer(
            topic,
            bootstrap_servers=self.kafka_config['bootstrap_servers'],
            value_deserializer=lambda x: json.loads(x.decode('utf-8'))
        )
        
        for message in consumer:
            # 处理实时用户行为数据
            event_data = message.value
            processed_event = self._process_event(event_data)
            
            # 更新实时特征缓存
            self._update_feature_cache(processed_event)
    
    def _process_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        """处理单个事件"""
        # 数据验证和清洗
        if not all(k in event for k in ['user_id', 'item_id', 'event_type']):
            return None
            
        # 添加处理时间戳
        import time
        event['processed_at'] = time.time()
        
        return event
    
    def _update_feature_cache(self, event: Dict[str, Any]):
        """更新Redis特征缓存"""
        import redis
        import json
        
        r = redis.from_url(settings.redis_url)
        
        # 更新用户最近行为
        user_key = f"user:{event['user_id']}:recent_actions"
        r.lpush(user_key, json.dumps(event))
        r.ltrim(user_key, 0, 99)  # 保持最近100个行为
        r.expire(user_key, 3600 * 24 * 7)  # 7天过期