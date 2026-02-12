import torch
import torch.nn as nn
import config
from data_process.feature_encoder import FeatureEncoder

class PersonalizedInputLayer(nn.Module):
    """个性化输入层：整合特征编码+PV融合，对应3.3节"""
    
    def __init__(self, vocab_sizes):
        super().__init__()
        self.feature_encoder = FeatureEncoder(vocab_sizes)
        self.embed_dim = config.EMBEDDING_DIM

    def forward(self, batch):
        """
        Args:
            batch: 数据加载器的批次字典
        Returns:
            input_emb: [batch, seq_len, embed_dim]  模型输入嵌入
            user_pv: [batch, embed_dim]  用户个性化向量
            mask: [batch, seq_len]  掩码
        """
        # 提取特征
        discrete_feats = batch["discrete_feats"].to(config.DEVICE)
        continuous_feats = batch["continuous_feats"].to(config.DEVICE)
        user_seqs = batch["user_seqs"].to(config.DEVICE)
        mask = batch["masks"].to(config.DEVICE)

        # 特征编码
        input_emb, user_pv = self.feature_encoder(
            discrete_feats=discrete_feats,
            continuous_feats=continuous_feats,
            user_seqs=user_seqs,
            masks=mask
        )

        return input_emb, user_pv, mask