import os
from loguru import logger
import torch

# ===================== 路径配置 =====================
# 原始数据路径（替换为你的本地路径）
RAW_ALL_STAGE_PATH = "/Users/cjh/Desktop/rerank/rerank_transformer/data/all_stage"
RAW_SEQ_50_PATH = "/Users/cjh/Desktop/rerank/rerank_transformer/data/seq_50"
# 处理后数据保存路径
PROCESSED_DATA_PATH = "./data/processed"
# 模型保存路径
MODEL_SAVE_PATH = "./checkpoints"
# 日志保存路径
LOG_PATH = "./logs"

# ===================== 数据配置 =====================
# 筛选条件
RERANK_INDEX_THRESHOLD = 10  # rerank_index < 20
SEQ_LENGTH = 10  # 重排序列固定长度
# 训练/测试时间划分
TRAIN_DATES = ["2024-01-15"] # ["2024-01-15", "2024-01-16", "2024-01-17"]
TEST_DATE = "2024-01-16"  # 替换为你的测试集日期
# 特征列定义
DISCRETE_FEATURES = [
    "user_id", "device_id", "gender", "province", "video_id", 
    "author_id", "category_level_two", "upload_type", "category_level_one"
]
CONTINUOUS_FEATURES = [
    "age", "duration", "upload_timestamp", "playing_time"
]
LABEL_COL = "effective_view"  # 主标签（有效观看）
MULTI_LABEL_COLS = ["like", "follow", "forward", "comment", "long_view"]  # 多目标标签

# ===================== 模型超参数 =====================
EMBEDDING_DIM = 32  # 嵌入维度
HIDDEN_DIM = 64    # Transformer隐藏层维度
NUM_HEADS = 1       # 多头注意力头数
NUM_LAYERS = 1     # Transformer层数
DROPOUT_RATE = 0.1  # dropout率
LEARNING_RATE = 1e-4  # 学习率
BATCH_SIZE = 32   # 批次大小
EPOCHS = 10         # 训练轮数
WEIGHT_DECAY = 1e-5 # 权重衰减
EARLY_STOP_PATIENCE = 3  # 早停耐心值

# ===================== 消融实验开关 =====================
# 是否使用用户行为序列（PV融合）
USE_USER_SEQ = False
# 是否使用混合位置编码（绝对+相对）
USE_MIX_POS_ENC = False
# 是否使用用户感知注意力机制
USE_USER_AWARE_ATT = False
# 是否使用位置加权ListNet损失
USE_POS_WEIGHT_LISTNET = False
# 是否使用多目标优化
USE_MULTI_TASK = False

# ===================== 设备配置 =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===================== 初始化目录 =====================
def init_dirs():
    os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)
    os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
    os.makedirs(LOG_PATH, exist_ok=True)
    # 配置日志
    logger.add(
        os.path.join(LOG_PATH, "rerank_train.log"),
        rotation="500MB",
        retention="7 days",
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}"
    )
    
# ================ 新增：Embedding 压缩配置 ================
HIGH_CARDINALITY_FEATS = ["video_id", "author_id"]   # 需要压缩的高基特征
MIN_FREQ = 10               # 出现次数低于此阈值的ID映射为0（UNK）

init_dirs()