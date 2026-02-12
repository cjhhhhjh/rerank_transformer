import torch
import numpy as np
from sklearn.metrics import roc_auc_score
from loguru import logger

def dcg_score(y_true, y_score, k=10):
    """计算DCG@k"""
    order = np.argsort(y_score)[::-1]
    y_true = np.take(y_true, order[:k])
    gain = 2 ** y_true - 1
    discounts = np.log2(np.arange(len(y_true)) + 2)
    return np.sum(gain / discounts)

def ndcg_score(y_true, y_score, k=10):
    """计算NDCG@k"""
    dcg_max = dcg_score(y_true, y_true, k)
    if dcg_max == 0:
        return 0
    return dcg_score(y_true, y_score, k) / dcg_max

def mrr_score(y_true, y_score):
    """计算MRR（Mean Reciprocal Rank）"""
    order = np.argsort(y_score)[::-1]
    y_true = np.take(y_true, order)
    rr = 0.0
    for i, val in enumerate(y_true):
        if val == 1:
            rr = 1.0 / (i + 1)
            break
    return rr

def request_auc_score(y_true, y_score, mask):
    """计算单请求内的AUC（仅考虑有效样本）"""
    # 过滤填充样本
    valid_idx = mask == 1
    if np.sum(valid_idx) < 2:  # 样本数不足，返回0
        return 0.0
    y_true_valid = y_true[valid_idx]
    y_score_valid = y_score[valid_idx]
    # 避免标签全相同
    if len(np.unique(y_true_valid)) < 2:
        return 0.0
    return roc_auc_score(y_true_valid, y_score_valid)

def evaluate_model(model, dataloader, k=10):
    """模型评估：计算NDCG@k、MRR、RequestAUC"""
    model.eval()
    ndcg_list = []
    mrr_list = []
    auc_list = []

    with torch.no_grad():
        for batch in dataloader:
            # 前向传播获取预测分数
            loss, pred_scores = model(batch)
            pred_scores = pred_scores.cpu().numpy()
            labels = batch["labels"].cpu().numpy()
            masks = batch["masks"].cpu().numpy()

            # 逐样本计算指标
            for i in range(len(pred_scores)):
                y_true = labels[i]
                y_score = pred_scores[i]
                mask = masks[i]

                # 过滤填充样本
                valid_idx = mask == 1
                if np.sum(valid_idx) == 0:
                    continue

                y_true_valid = y_true[valid_idx]
                y_score_valid = y_score[valid_idx]

                # 计算指标
                ndcg = ndcg_score(y_true_valid, y_score_valid, k=k)
                mrr = mrr_score(y_true_valid, y_score_valid)
                auc = request_auc_score(y_true, y_score, mask)

                ndcg_list.append(ndcg)
                mrr_list.append(mrr)
                auc_list.append(auc)

    # 计算平均指标
    avg_ndcg = np.mean(ndcg_list)
    avg_mrr = np.mean(mrr_list)
    avg_auc = np.mean(auc_list)

    logger.info(f"评估结果 - NDCG@{k}: {avg_ndcg:.4f}, MRR: {avg_mrr:.4f}, RequestAUC: {avg_auc:.4f}")
    return {
        "ndcg": avg_ndcg,
        "mrr": avg_mrr,
        "auc": avg_auc
    }