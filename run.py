import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from loguru import logger
import config
from data_process.data_loader import RerankDataLoader
from data_process.feature_encoder import FeatureEncoder
from model.rerank_model import RerankTransformer
from trainer.trainer import RerankTrainer
import torch

def main():
    """主运行脚本：数据加载→模型初始化→训练→测试"""
    logger.info("="*50 + " 开始重排序模型训练 " + "="*50)

    # 1. 数据加载
    logger.info("步骤1：加载数据并构建DataLoader")
    data_loader = RerankDataLoader()
    train_loader = data_loader.get_dataloader("train")
    test_loader = data_loader.get_dataloader("test")
    # 拆分验证集（取训练集的10%）
    val_size = int(0.1 * len(train_loader.dataset))
    train_size = len(train_loader.dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_loader.dataset, [train_size, val_size])
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # 2. 统计词表大小（优化：直接从处理后的数据统计）
    logger.info("步骤2：统计离散特征词表大小")
    vocab_sizes = data_loader.get_vocab_sizes_from_processed_data(split="train")

    # 3. 初始化模型
    logger.info("步骤3：初始化重排序Transformer模型")
    model = RerankTransformer(vocab_sizes)
    logger.info(f"模型参数总数：{sum(p.numel() for p in model.parameters()):,}")

    # 4. 初始化训练器
    logger.info("步骤4：初始化训练器")
    trainer = RerankTrainer(model, train_loader, val_loader, test_loader)

    # 5. 开始训练
    logger.info("步骤5：启动训练流程")
    trainer.train()

    logger.info("="*50 + " 训练完成 " + "="*50)

if __name__ == "__main__":
    main()