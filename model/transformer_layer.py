import torch
import torch.nn as nn
import torch.nn.functional as F
import config

class UserAwareMultiHeadAttention(nn.Module):
    """用户感知的多头注意力机制：融入用户PV向量"""
    
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim必须能被num_heads整除"

        # 注意力投影层
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # 用户感知权重（可选）
        self.use_user_aware = config.USE_USER_AWARE_ATT
        if self.use_user_aware:
            self.user_att_weight = nn.Linear(embed_dim, num_heads)  # 用户PV→每个头的权重

    def forward(self, query, key, value, user_pv, mask=None):
        """
        Args:
            query: [batch, seq_len, embed_dim]
            key/value: [batch, seq_len, embed_dim]
            user_pv: [batch, embed_dim]  用户个性化向量
            mask: [batch, seq_len]  注意力掩码（bool）
        Returns:
            attn_output: [batch, seq_len, embed_dim]
        """
        batch_size, seq_len, _ = query.shape

        # 1. 投影到多头
        q = self.q_proj(query).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 2. 计算注意力分数
        attn_scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # [batch, num_heads, seq_len, seq_len]

        # 3. 用户感知注意力加权（可选）
        if self.use_user_aware and user_pv is not None:
            user_weights = self.user_att_weight(user_pv)  # [batch, num_heads]
            user_weights = user_weights.unsqueeze(1).unsqueeze(1).expand(-1, -1, seq_len, seq_len)  # [batch, num_heads, seq_len, seq_len]
            attn_scores = attn_scores * user_weights

        # 4. 掩码处理
        if mask is not None:
            mask_expanded = mask.unsqueeze(1).unsqueeze(2).expand(attn_scores.shape)
            attn_scores = attn_scores.masked_fill(~mask_expanded, -1e9)

        # 5. 注意力权重归一化
        attn_weights = F.softmax(attn_scores, dim=-1)

        # 6. 计算输出
        attn_output = (attn_weights @ v).transpose(1, 2).reshape(batch_size, seq_len, self.embed_dim)
        attn_output = self.out_proj(attn_output)

        return attn_output

class TransformerEncoderLayer(nn.Module):
    """Transformer编码层：用户感知注意力 + 前馈网络 + 残差连接"""
    
    def __init__(self, embed_dim, num_heads, hidden_dim, dropout=0.1):
        super().__init__()
        # 多头注意力
        self.self_attn = UserAwareMultiHeadAttention(embed_dim, num_heads)
        # 前馈网络
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim)
        )
        # 层归一化
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, user_pv, mask):
        """
        Args:
            x: [batch, seq_len, embed_dim]
            user_pv: [batch, embed_dim]
            mask: [batch, seq_len]
        Returns:
            out: [batch, seq_len, embed_dim]
        """
        # 自注意力 + 残差
        attn_out = self.self_attn(x, x, x, user_pv, mask)
        x = self.norm1(x + self.dropout(attn_out))
        # 前馈网络 + 残差
        ff_out = self.feed_forward(x)
        out = self.norm2(x + self.dropout(ff_out))
        return out