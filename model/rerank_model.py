import torch
import torch.nn as nn
import config
from model.input_layer import PersonalizedInputLayer
from model.transformer_layer import TransformerEncoderLayer
from model.output_layer import ListwiseOutputLayer

class RerankTransformer(nn.Module):
    """整体重排序Transformer模型，对应3.2节"""
    
    def __init__(self, vocab_sizes):
        super().__init__()
        self.embed_dim = config.EMBEDDING_DIM
        self.hidden_dim = config.HIDDEN_DIM
        self.num_heads = config.NUM_HEADS
        self.num_layers = config.NUM_LAYERS
        self.num_multi_labels = len(config.MULTI_LABEL_COLS)

        # 1. 个性化输入层
        self.input_layer = PersonalizedInputLayer(vocab_sizes)

        # 2. Transformer编码层
        self.transformer_layers = nn.ModuleList([
            TransformerEncoderLayer(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                hidden_dim=self.hidden_dim,
                dropout=config.DROPOUT_RATE
            ) for _ in range(self.num_layers)
        ])

        # 3. Listwise输出层
        self.output_layer = ListwiseOutputLayer(
            embed_dim=self.embed_dim,
            num_multi_labels=self.num_multi_labels
        )

    def forward(self, batch):
        """
        Args:
            batch: 数据加载器的批次字典
        Returns:
            total_loss: 总损失
            main_pred: [batch, seq_len]  重排序预测分数
        """
        # 1. 输入层处理
        input_emb, user_pv, mask = self.input_layer(batch)

        # 2. Transformer编码
        encoder_output = input_emb
        for layer in self.transformer_layers:
            encoder_output = layer(encoder_output, user_pv, mask)

        # 3. 输出层计算损失和预测
        labels = batch["labels"].to(config.DEVICE)
        multi_labels = batch["multi_labels"].to(config.DEVICE)
        total_loss, main_pred = self.output_layer(
            encoder_output=encoder_output,
            labels=labels,
            multi_labels=multi_labels,
            mask=mask
        )

        return total_loss, main_pred