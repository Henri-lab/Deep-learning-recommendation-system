"""
数据加载器 - MovieLens-1M数据集处理

这个模块负责：
1. 下载MovieLens-1M数据集
2. 数据预处理和清洗
3. 生成训练/测试数据
4. 负采样生成
"""

import os
import zipfile
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import requests
from sklearn.preprocessing import LabelEncoder
import yaml

class MovieLensDataset(Dataset):
    """MovieLens数据集类"""
    
    def __init__(self, user_ids, item_ids, ratings):
        self.user_ids = torch.LongTensor(user_ids)
        self.item_ids = torch.LongTensor(item_ids) 
        self.ratings = torch.FloatTensor(ratings)
        
    def __len__(self):
        return len(self.user_ids)
    
    def __getitem__(self, idx):
        return self.user_ids[idx], self.item_ids[idx], self.ratings[idx]

class DataLoader:
    """数据加载和预处理类"""
    
    def __init__(self, config_path="configs/ncf_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_path = self.config['data']['data_path']
        self.processed_path = self.config['data']['processed_path']
        
        # 创建目录
        os.makedirs(self.data_path, exist_ok=True)
        os.makedirs(self.processed_path, exist_ok=True)
        
    def download_movielens(self):
        """下载MovieLens-1M数据集"""
        url = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
        zip_path = os.path.join(self.data_path, "ml-1m.zip")
        extract_path = self.data_path
        
        if not os.path.exists(os.path.join(self.data_path, "ml-1m")):
            print("正在下载MovieLens-1M数据集...")
            response = requests.get(url)
            with open(zip_path, 'wb') as f:
                f.write(response.content)
            
            print("正在解压数据集...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_path)
                
            print("数据集下载完成！")
        else:
            print("数据集已存在，跳过下载")
    
    def load_ratings(self):
        """加载评分数据"""
        ratings_file = os.path.join(self.data_path, "ml-1m/ratings.dat")
        
        # 读取评分数据
        ratings = pd.read_csv(
            ratings_file, 
            sep='::', 
            header=None,
            names=['user_id', 'item_id', 'rating', 'timestamp'],
            engine='python'
        )
        
        print(f"加载了 {len(ratings)} 条评分记录")
        print(f"用户数: {ratings['user_id'].nunique()}")
        print(f"物品数: {ratings['item_id'].nunique()}")
        print(f"评分分布:\\n{ratings['rating'].value_counts().sort_index()}")
        
        return ratings
    
    def preprocess_data(self, ratings):
        """数据预处理"""
        # 转换为隐式反馈 (评分>=4为正样本)
        ratings['label'] = (ratings['rating'] >= 4).astype(int)
        
        # 重新编码用户和物品ID
        user_encoder = LabelEncoder()
        item_encoder = LabelEncoder()
        
        ratings['user_id'] = user_encoder.fit_transform(ratings['user_id'])
        ratings['item_id'] = item_encoder.fit_transform(ratings['item_id'])
        
        self.num_users = len(user_encoder.classes_)
        self.num_items = len(item_encoder.classes_)
        
        print(f"重编码后 - 用户数: {self.num_users}, 物品数: {self.num_items}")
        
        # 保存编码器
        import pickle
        with open(os.path.join(self.processed_path, 'encoders.pkl'), 'wb') as f:
            pickle.dump({'user': user_encoder, 'item': item_encoder}, f)
        
        return ratings[['user_id', 'item_id', 'label']]
    
    def negative_sampling(self, ratings):
        """负采样生成负样本"""
        print("正在进行负采样...")
        
        # 获取用户的正样本物品
        user_pos_items = ratings[ratings['label'] == 1].groupby('user_id')['item_id'].apply(set).to_dict()
        
        negative_samples = []
        neg_ratio = self.config['data']['negative_sampling']
        
        for user_id, pos_items in user_pos_items.items():
            # 为每个用户生成负样本
            all_items = set(range(self.num_items))
            neg_items = all_items - pos_items
            
            # 随机采样负样本
            num_neg = min(len(pos_items) * neg_ratio, len(neg_items))
            sampled_neg_items = np.random.choice(list(neg_items), num_neg, replace=False)
            
            for item_id in sampled_neg_items:
                negative_samples.append([user_id, item_id, 0])
        
        # 合并正负样本
        neg_df = pd.DataFrame(negative_samples, columns=['user_id', 'item_id', 'label'])
        full_data = pd.concat([ratings, neg_df], ignore_index=True)
        
        print(f"负采样完成 - 正样本: {len(ratings)}, 负样本: {len(neg_df)}")
        
        return full_data.sample(frac=1, random_state=42).reset_index(drop=True)
    
    def train_test_split(self, data):
        """训练测试集划分"""
        test_ratio = self.config['data']['test_ratio']
        
        # 按用户划分，确保每个用户在训练和测试集都有数据
        train_data = []
        test_data = []
        
        for user_id in data['user_id'].unique():
            user_data = data[data['user_id'] == user_id]
            n_test = max(1, int(len(user_data) * test_ratio))
            
            # 随机选择测试样本
            test_idx = np.random.choice(user_data.index, n_test, replace=False)
            train_idx = user_data.index.difference(test_idx)
            
            test_data.append(user_data.loc[test_idx])
            train_data.append(user_data.loc[train_idx])
        
        train_df = pd.concat(train_data, ignore_index=True)
        test_df = pd.concat(test_data, ignore_index=True)
        
        print(f"数据划分完成 - 训练集: {len(train_df)}, 测试集: {len(test_df)}")
        
        return train_df, test_df
    
    def create_dataloaders(self):
        """创建数据加载器"""
        print("=== 开始数据预处理流程 ===")
        
        # 1. 下载数据
        self.download_movielens()
        
        # 2. 加载评分数据
        ratings = self.load_ratings()
        
        # 3. 数据预处理
        processed_ratings = self.preprocess_data(ratings)
        
        # 4. 负采样
        full_data = self.negative_sampling(processed_ratings)
        
        # 5. 训练测试集划分
        train_data, test_data = self.train_test_split(full_data)
        
        # 6. 创建Dataset
        train_dataset = MovieLensDataset(
            train_data['user_id'].values,
            train_data['item_id'].values, 
            train_data['label'].values
        )
        
        test_dataset = MovieLensDataset(
            test_data['user_id'].values,
            test_data['item_id'].values,
            test_data['label'].values
        )
        
        # 7. 创建DataLoader
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=self.config['system']['num_workers']
        )
        
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=self.config['evaluation']['test_batch_size'],
            shuffle=False,
            num_workers=self.config['system']['num_workers']
        )
        
        print("=== 数据预处理完成 ===")
        print(f"训练集大小: {len(train_dataset)}")
        print(f"测试集大小: {len(test_dataset)}")
        
        return train_loader, test_loader, self.num_users, self.num_items

def main():
    """测试数据加载器"""
    data_loader = DataLoader()
    train_loader, test_loader, num_users, num_items = data_loader.create_dataloaders()
    
    print(f"\\n数据加载器测试成功!")
    print(f"用户数: {num_users}")
    print(f"物品数: {num_items}")
    
    # 查看一个batch的数据
    for batch_idx, (users, items, labels) in enumerate(train_loader):
        print(f"\\nBatch {batch_idx + 1}:")
        print(f"Users shape: {users.shape}")
        print(f"Items shape: {items.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Labels distribution: {labels.sum().item()}/{len(labels)} positive")
        break

if __name__ == "__main__":
    main()