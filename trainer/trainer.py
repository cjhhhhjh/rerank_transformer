import os
import torch
import torch.optim as optim
from tqdm import tqdm
from loguru import logger
import config
from trainer.metrics import evaluate_model

class RerankTrainer:
    """重排序模型训练器：训练、验证、测试、早停、模型保存"""
    
    def __init__(self, model, train_loader, val_loader, test_loader):
        self.model = model.to(config.DEVICE)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        # 优化器
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
        # 学习率调度器
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=0.5,
            patience=2,
            verbose=True
        )

        # 早停相关
        self.early_stop_patience = config.EARLY_STOP_PATIENCE
        self.best_val_ndcg = 0.0
        self.patience_counter = 0
        self.best_model_path = os.path.join(config.MODEL_SAVE_PATH, "best_rerank_model.pth")

    def train_epoch(self, epoch):
        """单轮训练"""
        self.model.train()
        total_loss = 0.0
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{config.EPOCHS}")

        for batch in progress_bar:
            self.optimizer.zero_grad()

            # 前向传播
            loss, _ = self.model(batch)

            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)  # 梯度裁剪
            self.optimizer.step()

            # 累计损失
            total_loss += loss.item()
            avg_loss = total_loss / (progress_bar.n + 1)
            progress_bar.set_postfix({"loss": avg_loss})

        avg_epoch_loss = total_loss / len(self.train_loader)
        logger.info(f"Epoch {epoch+1} 训练完成 - 平均损失: {avg_epoch_loss:.4f}")
        return avg_epoch_loss

    def validate(self):
        """验证模型"""
        metrics = evaluate_model(self.model, self.val_loader)
        return metrics

    def test(self):
        """测试模型"""
        # 加载最佳模型
        if os.path.exists(self.best_model_path):
            self.model.load_state_dict(torch.load(self.best_model_path))
            logger.info(f"加载最佳模型：{self.best_model_path}")
        metrics = evaluate_model(self.model, self.test_loader)
        return metrics

    def train(self):
        """主训练流程"""
        logger.info("开始训练重排序Transformer模型...")
        logger.info(f"消融实验配置：\n"
                    f"USE_USER_SEQ: {config.USE_USER_SEQ}\n"
                    f"USE_MIX_POS_ENC: {config.USE_MIX_POS_ENC}\n"
                    f"USE_USER_AWARE_ATT: {config.USE_USER_AWARE_ATT}\n"
                    f"USE_POS_WEIGHT_LISTNET: {config.USE_POS_WEIGHT_LISTNET}\n"
                    f"USE_MULTI_TASK: {config.USE_MULTI_TASK}")

        for epoch in range(config.EPOCHS):
            # 训练
            self.train_epoch(epoch)
            
            # 验证
            val_metrics = self.validate()
            val_ndcg = val_metrics["ndcg"]

            # 学习率调度
            self.scheduler.step(val_ndcg)

            # 早停逻辑
            if val_ndcg > self.best_val_ndcg:
                self.best_val_ndcg = val_ndcg
                self.patience_counter = 0
                # 保存最佳模型
                torch.save(self.model.state_dict(), self.best_model_path)
                logger.info(f"保存最佳模型，验证NDCG@10: {val_ndcg:.4f}")
            else:
                self.patience_counter += 1
                logger.info(f"早停计数器: {self.patience_counter}/{self.early_stop_patience}")
                if self.patience_counter >= self.early_stop_patience:
                    logger.info("早停触发，停止训练")
                    break

        # 测试
        logger.info("开始测试最佳模型...")
        test_metrics = self.test()
        logger.info(f"测试结果 - NDCG@10: {test_metrics['ndcg']:.4f}, MRR: {test_metrics['mrr']:.4f}, RequestAUC: {test_metrics['auc']:.4f}")

        return test_metrics