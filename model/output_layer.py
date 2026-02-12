import torch
import torch.nn as nn
import torch.nn.functional as F
import config

class ListwiseOutputLayer(nn.Module):
    """Listwise输出层：位置加权ListNet损失 + 多目标优化，对应3.5节"""
    
    def __init__(self, embed_dim, num_multi_labels):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_multi_labels = num_multi_labels
        self.use_pos_weight = config.USE_POS_WEIGHT_LISTNET
        self.use_multi_task = config.USE_MULTI_TASK

        # 主任务预测头（有效观看）
        self.main_head = nn.Linear(embed_dim, 1)
        # 多目标预测头（可选）
        if self.use_multi_task:
            self.multi_head = nn.Linear(embed_dim, num_multi_labels)
        
        # 位置权重（可选）：前序位置权重更高
        if self.use_pos_weight:
            self.pos_weights = nn.Parameter(torch.linspace(1.0, 0.1, config.SEQ_LENGTH))  # 1→0.1递减

    def listnet_loss(self, pred_scores, true_scores, mask):
        """基础ListNet损失：交叉熵损失，仅考虑有效样本"""
        # pred_scores/true_scores: [batch, seq_len]
        # mask: [batch, seq_len] (bool)
        
        # 掩码处理：填充部分置为-∞
        pred_scores_masked = pred_scores.masked_fill(~mask, -1e9)
        true_scores_masked = true_scores.masked_fill(~mask, 0.0)

        # 计算softmax
        pred_probs = F.softmax(pred_scores_masked, dim=-1)
        true_probs = F.softmax(true_scores_masked, dim=-1)

        # 避免log(0)
        pred_probs = pred_probs.clamp(min=1e-8)
        true_probs = true_probs.clamp(min=1e-8)

        # 交叉熵损失
        loss = -torch.sum(true_probs * torch.log(pred_probs), dim=-1)
        return loss.mean()

    def pos_weighted_listnet_loss(self, pred_scores, true_scores, mask):
        """位置加权ListNet损失：前序位置权重更高"""
        batch_size = pred_scores.shape[0]
        # 位置权重扩展：[batch, seq_len]
        pos_weights_expanded = self.pos_weights.unsqueeze(0).expand(batch_size, -1).to(pred_scores.device)
        # 掩码+位置权重
        pos_weights_masked = pos_weights_expanded * mask.float()

        # 掩码处理分数
        pred_scores_masked = pred_scores.masked_fill(~mask, -1e9)
        true_scores_masked = true_scores.masked_fill(~mask, 0.0)

        # 计算加权softmax
        pred_probs = F.softmax(pred_scores_masked * pos_weights_masked, dim=-1)
        true_probs = F.softmax(true_scores_masked * pos_weights_masked, dim=-1)

        # 避免log(0)
        pred_probs = pred_probs.clamp(min=1e-8)
        true_probs = true_probs.clamp(min=1e-8)

        # 加权交叉熵损失
        loss = -torch.sum(true_probs * torch.log(pred_probs) * pos_weights_masked, dim=-1)
        return loss.mean()

    def forward(self, encoder_output, labels, multi_labels, mask):
        """
        Args:
            encoder_output: [batch, seq_len, embed_dim]  Transformer编码输出
            labels: [batch, seq_len]  主标签（有效观看）
            multi_labels: [batch, seq_len, num_multi_labels]  多目标标签
            mask: [batch, seq_len]  掩码
        Returns:
            total_loss: 总损失
            main_pred: [batch, seq_len]  主任务预测分数
        """
        # 1. 主任务预测
        main_pred = self.main_head(encoder_output).squeeze(-1)  # [batch, seq_len]

        # 2. 主损失计算
        if self.use_pos_weight:
            main_loss = self.pos_weighted_listnet_loss(main_pred, labels, mask)
        else:
            main_loss = self.listnet_loss(main_pred, labels, mask)

        # 3. 多目标损失（可选）
        multi_loss = 0.0
        if self.use_multi_task:
            multi_pred = self.multi_head(encoder_output)  # [batch, seq_len, num_multi_labels]
            # 多目标交叉熵损失（每个目标独立计算）
            for i in range(self.num_multi_labels):
                multi_pred_i = multi_pred[:, :, i]
                multi_labels_i = multi_labels[:, :, i]
                multi_loss_i = self.listnet_loss(multi_pred_i, multi_labels_i, mask)
                multi_loss += multi_loss_i / self.num_multi_labels

        # 4. 总损失
        total_loss = main_loss + 0.2 * multi_loss if self.use_multi_task else main_loss

        return total_loss, main_pred