"""
NCF模型训练脚本

这个脚本提供完整的训练流程，包括：
1. 数据加载和预处理
2. 模型创建和初始化
3. 训练循环和验证
4. 模型保存和日志记录
5. 评估指标计算
"""

import os
import sys
import time
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import argparse
from datetime import datetime

# 添加路径以导入本地模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.data_loader import DataLoader
from models.ncf import create_model, model_summary

class Trainer:
    """NCF模型训练器"""
    
    def __init__(self, config_path):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # 设置随机种子
        self.setup_seed(self.config['system']['seed'])
        
        # 设置设备
        self.device = torch.device(self.config['system']['device'])
        
        # 创建保存目录
        self.create_directories()
        
        # 初始化记录器
        self.train_losses = []
        self.val_losses = []
        self.val_aucs = []
        
    def setup_seed(self, seed):
        """设置随机种子以确保可复现性"""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        torch.backends.cudnn.deterministic = True
        
    def create_directories(self):
        """创建必要的目录"""
        for path in [self.config['save']['model_path'], 
                    self.config['save']['log_path'],
                    self.config['save']['figure_path']]:
            os.makedirs(path, exist_ok=True)
    
    def load_data(self):
        """加载数据"""
        print("=== 开始数据加载 ===")
        data_loader = DataLoader()
        train_loader, test_loader, num_users, num_items = data_loader.create_dataloaders()
        
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.num_users = num_users
        self.num_items = num_items
        
        print(f"数据加载完成: {num_users} 用户, {num_items} 物品")
        return train_loader, test_loader, num_users, num_items
    
    def create_model(self):
        """创建模型"""
        model_name = self.config['model']['name']
        model = create_model(model_name, self.num_users, self.num_items, self.config)
        model = model.to(self.device)
        
        model_summary(model, model_name.upper())
        
        return model
    
    def create_optimizer(self, model):
        """创建优化器"""
        optimizer_name = self.config['training']['optimizer']
        learning_rate = self.config['training']['learning_rate']
        weight_decay = self.config['training']['weight_decay']
        
        if optimizer_name.lower() == 'adam':
            optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        elif optimizer_name.lower() == 'sgd':
            optimizer = optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        else:
            raise ValueError(f"不支持的优化器: {optimizer_name}")
        
        return optimizer
    
    def train_epoch(self, model, optimizer, criterion):
        """训练一个epoch"""
        model.train()
        total_loss = 0
        num_batches = 0
        
        for batch_idx, (users, items, labels) in enumerate(self.train_loader):
            users = users.to(self.device)
            items = items.to(self.device)
            labels = labels.float().to(self.device)
            
            # 前向传播
            predictions = model(users, items).squeeze()
            loss = criterion(predictions, labels)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # 打印训练进度
            if (batch_idx + 1) % self.config['system']['log_interval'] == 0:
                print(f'Batch [{batch_idx + 1}/{len(self.train_loader)}], Loss: {loss.item():.4f}')
        
        return total_loss / num_batches
    
    def evaluate(self, model, criterion):
        """评估模型"""
        model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for users, items, labels in self.test_loader:
                users = users.to(self.device)
                items = items.to(self.device)
                labels = labels.float().to(self.device)
                
                predictions = model(users, items).squeeze()
                loss = criterion(predictions, labels)
                
                total_loss += loss.item()
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(self.test_loader)
        auc_score = roc_auc_score(all_labels, all_predictions)
        
        return avg_loss, auc_score
    
    def calculate_topk_metrics(self, model, k=10):
        """计算Top-K推荐指标"""
        model.eval()
        hits = 0
        total_users = 0
        
        # 简化版HR@K计算（完整版需要leave-one-out评估）
        with torch.no_grad():
            user_item_scores = {}
            for users, items, labels in self.test_loader:
                users = users.to(self.device)
                items = items.to(self.device)
                predictions = model(users, items).squeeze().cpu().numpy()
                
                for i in range(len(users)):
                    user_id = users[i].item()
                    item_id = items[i].item()
                    score = predictions[i]
                    label = labels[i].item()
                    
                    if user_id not in user_item_scores:
                        user_item_scores[user_id] = []
                    user_item_scores[user_id].append((item_id, score, label))
            
            # 计算每个用户的HR@K
            for user_id, item_scores in user_item_scores.items():
                if len(item_scores) < k:
                    continue
                    
                # 按分数排序，取top-k
                item_scores.sort(key=lambda x: x[1], reverse=True)
                top_k_items = item_scores[:k]
                
                # 检查top-k中是否有正样本
                has_positive = any(label == 1 for _, _, label in top_k_items)
                if has_positive:
                    hits += 1
                total_users += 1
        
        hr_at_k = hits / total_users if total_users > 0 else 0
        return hr_at_k
    
    def save_model(self, model, optimizer, epoch, loss, is_best=False):
        """保存模型"""
        model_state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
            'config': self.config
        }
        
        # 保存当前模型
        model_path = os.path.join(self.config['save']['model_path'], f'ncf_epoch_{epoch}.pth')
        torch.save(model_state, model_path)
        
        # 保存最佳模型
        if is_best:
            best_model_path = os.path.join(self.config['save']['model_path'], 'ncf_best.pth')
            torch.save(model_state, best_model_path)
            print(f"保存最佳模型到: {best_model_path}")
    
    def plot_training_curves(self):
        """绘制训练曲线"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # 损失曲线
        ax1.plot(self.train_losses, label='Training Loss', color='blue')
        ax1.plot(self.val_losses, label='Validation Loss', color='red')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)
        
        # AUC曲线
        ax2.plot(self.val_aucs, label='Validation AUC', color='green')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('AUC Score')
        ax2.set_title('Validation AUC Score')
        ax2.legend()
        ax2.grid(True)
        
        # 保存图像
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        figure_path = os.path.join(self.config['save']['figure_path'], f'training_curves_{timestamp}.png')
        plt.tight_layout()
        plt.savefig(figure_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"训练曲线已保存到: {figure_path}")
    
    def train(self):
        """完整训练流程"""
        print("\\n🚀 开始NCF模型训练")
        print("=" * 60)
        
        # 1. 加载数据
        train_loader, test_loader, num_users, num_items = self.load_data()
        
        # 2. 创建模型
        model = self.create_model()
        
        # 3. 创建优化器和损失函数
        optimizer = self.create_optimizer(model)
        criterion = nn.BCELoss()  # 二元交叉熵损失
        
        # 4. 训练参数
        epochs = self.config['training']['epochs']
        early_stopping = self.config['training']['early_stopping']
        best_auc = 0
        patience_counter = 0
        
        print(f"\\n开始训练 {epochs} 个epoch...")
        start_time = time.time()
        
        # 5. 训练循环
        for epoch in range(epochs):
            epoch_start_time = time.time()
            
            # 训练
            train_loss = self.train_epoch(model, optimizer, criterion)
            
            # 验证
            val_loss, val_auc = self.evaluate(model, criterion)
            
            # 计算HR@10
            hr_at_10 = self.calculate_topk_metrics(model, k=10)
            
            # 记录指标
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_aucs.append(val_auc)
            
            epoch_time = time.time() - epoch_start_time
            
            # 打印进度
            print(f"Epoch [{epoch+1}/{epochs}] - "
                  f"Train Loss: {train_loss:.4f}, "
                  f"Val Loss: {val_loss:.4f}, "
                  f"Val AUC: {val_auc:.4f}, "
                  f"HR@10: {hr_at_10:.4f}, "
                  f"Time: {epoch_time:.2f}s")
            
            # 保存最佳模型
            is_best = val_auc > best_auc
            if is_best:
                best_auc = val_auc
                patience_counter = 0
                self.save_model(model, optimizer, epoch + 1, val_loss, is_best=True)
            else:
                patience_counter += 1
            
            # 早停
            if patience_counter >= early_stopping:
                print(f"\\n早停触发! 已连续 {early_stopping} 个epoch无改进")
                break
        
        total_time = time.time() - start_time
        print(f"\\n训练完成! 总用时: {total_time:.2f}秒")
        print(f"最佳验证AUC: {best_auc:.4f}")
        
        # 6. 绘制训练曲线
        self.plot_training_curves()
        
        # 7. 最终评估
        print("\\n=== 最终模型评估 ===")
        final_loss, final_auc = self.evaluate(model, criterion)
        final_hr_10 = self.calculate_topk_metrics(model, k=10)
        
        print(f"最终测试损失: {final_loss:.4f}")
        print(f"最终测试AUC: {final_auc:.4f}")
        print(f"最终HR@10: {final_hr_10:.4f}")
        
        return model

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='NCF模型训练')
    parser.add_argument('--config', type=str, default='configs/ncf_config.yaml', 
                        help='配置文件路径')
    args = parser.parse_args()
    
    # 检查配置文件是否存在
    if not os.path.exists(args.config):
        print(f"配置文件不存在: {args.config}")
        return
    
    # 创建训练器并开始训练
    trainer = Trainer(args.config)
    model = trainer.train()
    
    print("\\n🎉 训练完成! 现在可以:")
    print("1. 查看保存的模型文件")
    print("2. 分析训练曲线图")
    print("3. 在Jupyter中进行更深入的分析")

if __name__ == "__main__":
    main()