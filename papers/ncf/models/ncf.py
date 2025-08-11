"""
Neural Collaborative Filtering (NCF) 模型实现

基于论文: Neural Collaborative Filtering (WWW 2017)
作者: Xiangnan He, Lizi Liao, Hanwang Zhang, Liqiang Nie, Xia Hu, Tat-Seng Chua

这个模块实现了完整的NCF模型，包括：
1. GMF (Generalized Matrix Factorization) - 广义矩阵分解
2. MLP (Multi-Layer Perceptron) - 多层感知机  
3. NCF - 融合GMF和MLP的神经协同过滤模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class GMF(nn.Module):
    """
    Generalized Matrix Factorization (GMF) 模型
    
    传统矩阵分解的神经网络版本，使用element-wise乘积
    """
    
    def __init__(self, num_users, num_items, embedding_dim):
        super(GMF, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        
        # 用户和物品的嵌入层
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # 输出层
        self.output_layer = nn.Linear(embedding_dim, 1)
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)
        nn.init.kaiming_uniform_(self.output_layer.weight)
    
    def forward(self, user_ids, item_ids):
        """
        前向传播
        
        Args:
            user_ids: 用户ID张量 [batch_size]
            item_ids: 物品ID张量 [batch_size]
            
        Returns:
            predictions: 预测评分 [batch_size, 1]
        """
        # 获取用户和物品嵌入
        user_embedding = self.user_embedding(user_ids)  # [batch_size, embedding_dim]
        item_embedding = self.item_embedding(item_ids)  # [batch_size, embedding_dim]
        
        # Element-wise乘积 (Hadamard product)
        gmf_vector = user_embedding * item_embedding  # [batch_size, embedding_dim]
        
        # 输出层
        predictions = self.output_layer(gmf_vector)  # [batch_size, 1]
        
        return predictions


class MLP(nn.Module):
    """
    Multi-Layer Perceptron (MLP) 模型
    
    使用多层神经网络学习用户-物品交互的复杂模式
    """
    
    def __init__(self, num_users, num_items, embedding_dim, hidden_dims, dropout=0.2):
        super(MLP, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.hidden_dims = hidden_dims
        
        # 用户和物品的嵌入层
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # MLP层
        mlp_layers = []
        input_dim = embedding_dim * 2  # 用户和物品嵌入拼接
        
        for hidden_dim in hidden_dims:
            mlp_layers.append(nn.Linear(input_dim, hidden_dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(dropout))
            input_dim = hidden_dim
        
        self.mlp = nn.Sequential(*mlp_layers)
        
        # 输出层
        self.output_layer = nn.Linear(hidden_dims[-1], 1)
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)
        
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight)
        
        nn.init.kaiming_uniform_(self.output_layer.weight)
    
    def forward(self, user_ids, item_ids):
        """
        前向传播
        
        Args:
            user_ids: 用户ID张量 [batch_size]
            item_ids: 物品ID张量 [batch_size]
            
        Returns:
            predictions: 预测评分 [batch_size, 1]
        """
        # 获取用户和物品嵌入
        user_embedding = self.user_embedding(user_ids)  # [batch_size, embedding_dim]
        item_embedding = self.item_embedding(item_ids)  # [batch_size, embedding_dim]
        
        # 拼接用户和物品嵌入
        mlp_input = torch.cat([user_embedding, item_embedding], dim=1)  # [batch_size, embedding_dim * 2]
        
        # MLP层
        mlp_output = self.mlp(mlp_input)  # [batch_size, hidden_dims[-1]]
        
        # 输出层
        predictions = self.output_layer(mlp_output)  # [batch_size, 1]
        
        return predictions


class NCF(nn.Module):
    """
    Neural Collaborative Filtering (NCF) 模型
    
    融合GMF和MLP的优势，结合线性和非线性交互建模
    """
    
    def __init__(self, num_users, num_items, embedding_dim, hidden_dims, dropout=0.2):
        super(NCF, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        
        # GMF组件的嵌入层
        self.gmf_user_embedding = nn.Embedding(num_users, embedding_dim)
        self.gmf_item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # MLP组件的嵌入层
        self.mlp_user_embedding = nn.Embedding(num_users, embedding_dim)
        self.mlp_item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # MLP层
        mlp_layers = []
        input_dim = embedding_dim * 2
        
        for hidden_dim in hidden_dims:
            mlp_layers.append(nn.Linear(input_dim, hidden_dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(dropout))
            input_dim = hidden_dim
        
        self.mlp = nn.Sequential(*mlp_layers)
        
        # 融合层：将GMF和MLP的输出拼接
        concat_dim = embedding_dim + hidden_dims[-1]
        self.output_layer = nn.Linear(concat_dim, 1)
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        # GMF嵌入层
        nn.init.normal_(self.gmf_user_embedding.weight, std=0.1)
        nn.init.normal_(self.gmf_item_embedding.weight, std=0.1)
        
        # MLP嵌入层
        nn.init.normal_(self.mlp_user_embedding.weight, std=0.1)
        nn.init.normal_(self.mlp_item_embedding.weight, std=0.1)
        
        # MLP层
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight)
        
        # 输出层
        nn.init.kaiming_uniform_(self.output_layer.weight)
    
    def forward(self, user_ids, item_ids):
        """
        前向传播
        
        Args:
            user_ids: 用户ID张量 [batch_size]
            item_ids: 物品ID张量 [batch_size]
            
        Returns:
            predictions: 预测评分 [batch_size, 1]
        """
        # === GMF组件 ===
        gmf_user_emb = self.gmf_user_embedding(user_ids)  # [batch_size, embedding_dim]
        gmf_item_emb = self.gmf_item_embedding(item_ids)  # [batch_size, embedding_dim]
        gmf_vector = gmf_user_emb * gmf_item_emb  # [batch_size, embedding_dim]
        
        # === MLP组件 ===
        mlp_user_emb = self.mlp_user_embedding(user_ids)  # [batch_size, embedding_dim]
        mlp_item_emb = self.mlp_item_embedding(item_ids)  # [batch_size, embedding_dim]
        mlp_input = torch.cat([mlp_user_emb, mlp_item_emb], dim=1)  # [batch_size, embedding_dim * 2]
        mlp_output = self.mlp(mlp_input)  # [batch_size, hidden_dims[-1]]
        
        # === 特征融合 ===
        concat_features = torch.cat([gmf_vector, mlp_output], dim=1)  # [batch_size, embedding_dim + hidden_dims[-1]]
        
        # === 最终预测 ===
        predictions = torch.sigmoid(self.output_layer(concat_features))  # [batch_size, 1]
        
        return predictions
    
    def predict(self, user_ids, item_ids):
        """
        预测方法（用于推理）
        
        Args:
            user_ids: 用户ID
            item_ids: 物品ID
            
        Returns:
            predictions: 预测概率
        """
        self.eval()
        with torch.no_grad():
            predictions = self.forward(user_ids, item_ids)
        return predictions.squeeze().cpu().numpy()
    
    def recommend(self, user_id, item_ids, top_k=10):
        """
        为指定用户推荐物品
        
        Args:
            user_id: 目标用户ID
            item_ids: 候选物品ID列表
            top_k: 推荐物品数量
            
        Returns:
            recommended_items: 推荐的物品ID列表
            scores: 对应的预测分数
        """
        self.eval()
        
        # 准备输入
        user_ids = torch.LongTensor([user_id] * len(item_ids))
        item_ids = torch.LongTensor(item_ids)
        
        # 预测分数
        with torch.no_grad():
            scores = self.forward(user_ids, item_ids).squeeze().cpu().numpy()
        
        # 获取top-k推荐
        top_indices = np.argsort(scores)[-top_k:][::-1]
        recommended_items = [item_ids[i].item() for i in top_indices]
        top_scores = [scores[i] for i in top_indices]
        
        return recommended_items, top_scores


def create_model(model_name, num_users, num_items, config):
    """
    模型工厂函数
    
    Args:
        model_name: 模型名称 ('gmf', 'mlp', 'ncf')
        num_users: 用户数量
        num_items: 物品数量  
        config: 模型配置
        
    Returns:
        model: 创建的模型实例
    """
    embedding_dim = config['model']['embedding_dim']
    hidden_dims = config['model']['hidden_dims']
    dropout = config['model']['dropout']
    
    if model_name.lower() == 'gmf':
        return GMF(num_users, num_items, embedding_dim)
    elif model_name.lower() == 'mlp':
        return MLP(num_users, num_items, embedding_dim, hidden_dims, dropout)
    elif model_name.lower() == 'ncf':
        return NCF(num_users, num_items, embedding_dim, hidden_dims, dropout)
    else:
        raise ValueError(f"不支持的模型类型: {model_name}")


def count_parameters(model):
    """计算模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model, model_name="NCF"):
    """打印模型摘要信息"""
    print(f"\\n=== {model_name} 模型摘要 ===")
    print(f"总参数数量: {count_parameters(model):,}")
    print(f"模型结构:")
    print(model)
    print("=" * 50)


# 测试代码
if __name__ == "__main__":
    # 测试参数
    num_users, num_items = 1000, 500
    embedding_dim = 64
    hidden_dims = [128, 64, 32]
    batch_size = 32
    
    # 创建虚拟配置
    config = {
        'model': {
            'embedding_dim': embedding_dim,
            'hidden_dims': hidden_dims,
            'dropout': 0.2
        }
    }
    
    # 测试所有模型
    models = ['gmf', 'mlp', 'ncf']
    
    for model_name in models:
        print(f"\\n测试 {model_name.upper()} 模型...")
        
        model = create_model(model_name, num_users, num_items, config)
        model_summary(model, model_name.upper())
        
        # 测试前向传播
        user_ids = torch.randint(0, num_users, (batch_size,))
        item_ids = torch.randint(0, num_items, (batch_size,))
        
        predictions = model(user_ids, item_ids)
        print(f"输入形状: users {user_ids.shape}, items {item_ids.shape}")
        print(f"输出形状: {predictions.shape}")
        print(f"预测值范围: [{predictions.min().item():.4f}, {predictions.max().item():.4f}]")
        
        if model_name == 'ncf':
            # 测试推荐功能
            recommended_items, scores = model.recommend(0, list(range(10)), top_k=5)
            print(f"用户0的推荐结果: {recommended_items}")
            print(f"推荐分数: {[f'{s:.4f}' for s in scores]}")
    
    print("\\n所有模型测试完成！ ✅")