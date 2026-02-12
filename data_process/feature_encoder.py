import torch
import torch.nn as nn
import config

class FeatureEncoder(nn.Module):
    """特征编码器：离散特征嵌入 + 连续特征归一化 + 位置编码 + 用户PV融合（已适配压缩后词表）"""

    def __init__(self, feature_vocab_sizes):
        """
        Args:
            feature_vocab_sizes: dict, 键为离散特征名，值为词表大小（压缩后的）
        """
        super().__init__()
        self.embedding_dim = config.EMBEDDING_DIM
        self.discrete_features = config.DISCRETE_FEATURES
        self.continuous_features = config.CONTINUOUS_FEATURES
        self.seq_length = config.SEQ_LENGTH
        self.use_mix_pos_enc = config.USE_MIX_POS_ENC
        self.use_user_seq = config.USE_USER_SEQ

        # 1. 离散特征Embedding层（词表大小 = 压缩后的最大ID + 1）
        self.discrete_embeddings = nn.ModuleDict()
        for feat_name in self.discrete_features:
            vocab_size = feature_vocab_sizes.get(feat_name, 0)
            # 注意：vocab_size 是从数据中统计的最大非零ID，+1 包含填充0
            self.discrete_embeddings[feat_name] = nn.Embedding(
                num_embeddings=vocab_size + 1,
                embedding_dim=self.embedding_dim,
                padding_idx=0
            )

        # 2. 连续特征投影层
        if self.continuous_features:
            self.continuous_proj = nn.Linear(len(self.continuous_features), self.embedding_dim)
            self.continuous_norm = nn.LayerNorm(self.embedding_dim)

        # 3. 位置编码
        if self.use_mix_pos_enc:
            self.abs_pos_emb = nn.Embedding(self.seq_length, self.embedding_dim)
            self.rel_pos_matrix = nn.Parameter(torch.randn(self.seq_length, self.seq_length, self.embedding_dim))

        # 4. 用户序列PV层（暂未启用，保持占位）
        if self.use_user_seq:
            self.user_seq_emb = nn.Embedding(1000000 + 1, self.embedding_dim, padding_idx=0)
            self.user_pv_proj = nn.Linear(self.embedding_dim * 50, self.embedding_dim)

    def forward(self, discrete_feats, continuous_feats, user_seqs, masks):
        """
        Args:
            discrete_feats: [batch, seq_len, num_discrete]  (压缩后的ID)
            continuous_feats: [batch, seq_len, num_continuous]
            user_seqs: [batch, 50]
            masks: [batch, seq_len]  (bool)
        Returns:
            input_emb: [batch, seq_len, embedding_dim]
            user_pv: [batch, embedding_dim] or None
        """
        batch_size, seq_len, _ = discrete_feats.shape

        # 1. 离散特征嵌入融合（多特征平均）
        discrete_emb_list = []
        for i, feat_name in enumerate(self.discrete_features):
            feat_vals = discrete_feats[:, :, i]          # [batch, seq_len]
            emb = self.discrete_embeddings[feat_name](feat_vals)  # [batch, seq_len, emb_dim]
            discrete_emb_list.append(emb)
        # 简单平均池化融合（可替换为注意力等）
        discrete_emb = torch.stack(discrete_emb_list, dim=-1).mean(dim=-1)  # [batch, seq_len, emb_dim]

        # 2. 连续特征处理
        if self.continuous_features:
            continuous_emb = self.continuous_proj(continuous_feats)  # [batch, seq_len, emb_dim]
            continuous_emb = self.continuous_norm(continuous_emb)
        else:
            continuous_emb = torch.zeros_like(discrete_emb)

        # 3. 基础融合
        base_emb = discrete_emb + continuous_emb

        # 4. 位置编码
        if self.use_mix_pos_enc:
            abs_pos_ids = torch.arange(seq_len, device=base_emb.device).unsqueeze(0).expand(batch_size, -1)
            abs_pos_emb = self.abs_pos_emb(abs_pos_ids)
            rel_pos_emb = self.rel_pos_matrix[:seq_len, :seq_len, :].unsqueeze(0).expand(batch_size, -1, -1, -1)
            rel_pos_emb = rel_pos_emb.sum(dim=2)  # 简化处理
            base_emb = base_emb + abs_pos_emb + rel_pos_emb

        # 5. 掩码（padding部分置0）
        base_emb = base_emb * masks.unsqueeze(-1)

        # 6. 用户PV向量（未启用）
        user_pv = None
        if self.use_user_seq:
            user_seq_emb = self.user_seq_emb(user_seqs)   # [batch, 50, emb_dim]
            user_seq_emb_flat = user_seq_emb.reshape(batch_size, -1)
            user_pv = self.user_pv_proj(user_seq_emb_flat)
            base_emb = base_emb + user_pv.unsqueeze(1)

        return base_emb, user_pv