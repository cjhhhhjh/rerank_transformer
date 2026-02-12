import os
import pickle
import pandas as pd
import numpy as np
from tqdm import tqdm
from loguru import logger
import config

class RerankDataLoader:
    """重排序数据加载器：负责数据筛选、序列拼接、填充、保存/加载处理后数据"""

    def __init__(self):
        self.rerank_threshold = config.RERANK_INDEX_THRESHOLD
        self.seq_length = config.SEQ_LENGTH
        self.processed_path = config.PROCESSED_DATA_PATH
        self.raw_all_stage_path = config.RAW_ALL_STAGE_PATH
        self.raw_seq_50_path = config.RAW_SEQ_50_PATH
        self.discrete_features = config.DISCRETE_FEATURES
        self.continuous_features = config.CONTINUOUS_FEATURES
        self.label_col = config.LABEL_COL
        self.multi_label_cols = config.MULTI_LABEL_COLS
        self.high_cardinality_feats = config.HIGH_CARDINALITY_FEATS
        self.min_freq = config.MIN_FREQ

        self.num_discrete = len(self.discrete_features)
        self.num_continuous = len(self.continuous_features)
        self.num_multi_labels = len(self.multi_label_cols)

    def load_raw_all_stage_data(self, dates):
        """加载原始all_stage数据，并清理列名（去掉首尾空格）"""
        df_list = []
        for date in dates:
            file_path = os.path.join(self.raw_all_stage_path, f"{date}.feather")
            if not os.path.exists(file_path):
                logger.warning(f"原始数据文件不存在：{file_path}")
                continue
            df = pd.read_feather(file_path)
            df.columns = df.columns.str.strip()
            df["date"] = date
            df["request_id"] = df["request_id"].astype(str)
            df_list.append(df)
            logger.info(f"加载{date}数据，行数：{len(df)}，列名：{list(df.columns)}")
        if not df_list:
            raise ValueError("未加载到任何all_stage数据！")
        df_all = pd.concat(df_list, ignore_index=True)

        # 同步清理配置中的特征名
        self.discrete_features = [feat.strip() for feat in self.discrete_features]
        self.continuous_features = [feat.strip() for feat in self.continuous_features]

        # 校验特征列是否存在
        missing_feats = [feat for feat in self.discrete_features + self.continuous_features
                        if feat not in df_all.columns]
        if missing_feats:
            raise KeyError(f"以下特征列在数据中不存在：{missing_feats}，数据中所有列名：{list(df_all.columns)}")

        return df_all

    def load_user_seq_data(self, dates):
        """加载用户行为序列数据（当前未使用）"""
        user_seq_dict = {}
        for date in dates:
            file_path = os.path.join(self.raw_seq_50_path, f"{date}.pkl")
            if not os.path.exists(file_path):
                logger.warning(f"用户序列文件不存在：{file_path}")
                continue
            with open(file_path, "rb") as f:
                seq_data = pickle.load(f)
            seq_data_str = {str(k): v for k, v in seq_data.items()}
            user_seq_dict.update(seq_data_str)
            logger.info(f"加载{date}用户序列，用户数：{len(seq_data)}")
        return user_seq_dict

    # ==================== 核心新增：高基特征压缩 ====================
    def compress_high_cardinality_features(self, df):
        """
        对高基离散特征进行频率截断，将低频ID映射为0（UNK）
        必须在对df进行任何分组、筛选之前调用！
        """
        for feat in self.high_cardinality_feats:
            if feat not in df.columns:
                logger.warning(f"高基特征 {feat} 不在数据中，跳过压缩")
                continue

            logger.info(f"开始压缩特征：{feat}")
            # 1. 统计频率
            value_counts = df[feat].value_counts()
            # 2. 保留出现次数 >= min_freq 的ID
            valid_ids = value_counts[value_counts >= self.min_freq].index
            # 3. 建立映射：有效ID → 1..N，无效 → 0
            id_to_idx = {id_: i+1 for i, id_ in enumerate(sorted(valid_ids))}
            # 4. 转换列（必须使用 .map 避免链式赋值警告）
            df[feat] = df[feat].map(id_to_idx).fillna(0).astype(np.int64)

            logger.info(f"特征 {feat} 压缩完成：原始唯一值数={len(value_counts)}，压缩后={len(valid_ids)}")
        return df
    # ============================================================

    def filter_and_group_data(self, df):
        """筛选rerank_index<20的样本，并按request_id分组"""
        df_filtered = df[df["rerank_index"] < self.rerank_threshold].copy()
        logger.info(f"筛选后数据行数：{len(df_filtered)}（原始：{len(df)}）")

        df_filtered = df_filtered.sort_values(["request_id", "rerank_index"])
        grouped = df_filtered.groupby("request_id")
        logger.info(f"分组后request_id数量：{len(grouped)}")
        return grouped

    def pad_sequence(self, seq, pad_dim, pad_value=0):
        """支持多维序列的填充"""
        seq_len = len(seq)
        if seq_len >= self.seq_length:
            return seq[:self.seq_length]
        pad_len = self.seq_length - seq_len
        if isinstance(pad_dim, int) and pad_dim > 1:
            pad_item = [pad_value] * pad_dim
        else:
            pad_item = pad_value
        pad_seq = [pad_item for _ in range(pad_len)]
        return seq + pad_seq

    def enforce_fixed_length(self, lst, fixed_length, pad_value=0):
        """强制将列表转为固定长度（截断/填充）"""
        if len(lst) > fixed_length:
            return lst[:fixed_length]
        elif len(lst) < fixed_length:
            return lst + [pad_value] * (fixed_length - len(lst))
        else:
            return lst

    def build_rerank_sequences(self, grouped, user_seq_dict=None):
        """构建重排序序列数据（已完善形状校验）"""
        processed_data = {
            "request_ids": [],
            "discrete_feats": [],
            "continuous_feats": [],
            "labels": [],
            "multi_labels": [],
            "masks": [],
            "user_seqs": []
        }

        abnormal_samples = 0

        for req_id, group in tqdm(grouped, desc="构建重排序序列"):
            req_id_str = str(req_id)
            group_len = len(group)
            group = group.reset_index(drop=True)

            # 填充缺失值
            for feat in self.discrete_features + self.continuous_features:
                if feat in group.columns:
                    group[feat] = group[feat].fillna(0)
                else:
                    logger.warning(f"特征{feat}不存在，填充为0")
                    group[feat] = 0

            discrete_vals = group[self.discrete_features].values.tolist()
            continuous_vals = group[self.continuous_features].values.tolist()
            label_vals = group[self.label_col].fillna(0).values.tolist()
            multi_label_vals = group[self.multi_label_cols].fillna(0).values.tolist()

            # 填充到固定序列长度
            discrete_padded = self.pad_sequence(discrete_vals, self.num_discrete, 0)
            continuous_padded = self.pad_sequence(continuous_vals, self.num_continuous, 0.0)
            label_padded = self.pad_sequence(label_vals, 1, 0)
            multi_label_padded = self.pad_sequence(multi_label_vals, self.num_multi_labels, 0)

            # 掩码
            mask = [1] * group_len
            mask = self.enforce_fixed_length(mask, self.seq_length, 0)
            if len(mask) != self.seq_length:
                abnormal_samples += 1
                logger.warning(f"req_id {req_id_str} mask长度异常：{len(mask)}，已修正")

            # 用户序列（未启用）
            if user_seq_dict and config.USE_USER_SEQ:
                if "_" in req_id_str:
                    user_id = req_id_str.split("_")[0]
                else:
                    user_id = req_id_str
                user_seq = user_seq_dict.get(user_id, [0]*50)
            else:
                user_seq = [0]*50
            user_seq = self.enforce_fixed_length(user_seq, 50, 0)

            # 最终强制对齐（兜底）
            discrete_padded = self.enforce_fixed_length(discrete_padded, self.seq_length, [0]*self.num_discrete)
            continuous_padded = self.enforce_fixed_length(continuous_padded, self.seq_length, [0.0]*self.num_continuous)
            label_padded = self.enforce_fixed_length(label_padded, self.seq_length, 0)
            multi_label_padded = self.enforce_fixed_length(multi_label_padded, self.seq_length, [0]*self.num_multi_labels)

            processed_data["request_ids"].append(req_id_str)
            processed_data["discrete_feats"].append(discrete_padded)
            processed_data["continuous_feats"].append(continuous_padded)
            processed_data["labels"].append(label_padded)
            processed_data["multi_labels"].append(multi_label_padded)
            processed_data["masks"].append(mask)
            processed_data["user_seqs"].append(user_seq)

        if abnormal_samples > 0:
            logger.warning(f"发现{abnormal_samples}个异常样本，已强制修正长度")

        # ---------- 统一转换为numpy数组（保证形状一致）----------
        batch_size = len(processed_data["discrete_feats"])
        # 离散特征
        discrete_arr = np.empty((batch_size, self.seq_length, self.num_discrete), dtype=np.int64)
        for i, seq in enumerate(processed_data["discrete_feats"]):
            discrete_arr[i] = np.array(seq, dtype=np.int64)
        # 连续特征
        continuous_arr = np.empty((batch_size, self.seq_length, self.num_continuous), dtype=np.float32)
        for i, seq in enumerate(processed_data["continuous_feats"]):
            continuous_arr[i] = np.array(seq, dtype=np.float32)
        # 标签
        labels_arr = np.empty((batch_size, self.seq_length), dtype=np.float32)
        for i, seq in enumerate(processed_data["labels"]):
            labels_arr[i] = np.array(seq, dtype=np.float32)
        # 多标签
        multi_labels_arr = np.empty((batch_size, self.seq_length, self.num_multi_labels), dtype=np.float32)
        for i, seq in enumerate(processed_data["multi_labels"]):
            multi_labels_arr[i] = np.array(seq, dtype=np.float32)
        # 掩码
        masks_arr = np.empty((batch_size, self.seq_length), dtype=np.int8)
        for i, seq in enumerate(processed_data["masks"]):
            masks_arr[i] = np.array(seq, dtype=np.int8)
        masks_arr = masks_arr.astype(np.bool_)
        # 用户序列
        user_seqs_arr = np.empty((batch_size, 50), dtype=np.int64)
        for i, seq in enumerate(processed_data["user_seqs"]):
            user_seqs_arr[i] = np.array(seq, dtype=np.int64)

        processed_data["discrete_feats"] = discrete_arr
        processed_data["continuous_feats"] = continuous_arr
        processed_data["labels"] = labels_arr
        processed_data["multi_labels"] = multi_labels_arr
        processed_data["masks"] = masks_arr
        processed_data["user_seqs"] = user_seqs_arr

        logger.info(f"处理完成：样本数={len(processed_data['request_ids'])}, 序列长度={self.seq_length}")
        logger.info(f"离散特征形状：{processed_data['discrete_feats'].shape}")
        logger.info(f"连续特征形状：{processed_data['continuous_feats'].shape}")
        logger.info(f"掩码形状：{processed_data['masks'].shape}")
        return processed_data

    def save_processed_data(self, data, split="train"):
        save_path = os.path.join(self.processed_path, f"rerank_{split}.pkl")
        with open(save_path, "wb") as f:
            pickle.dump(data, f)
        logger.info(f"处理后的数据已保存到：{save_path}")
        return save_path

    def load_processed_data(self, split="train"):
        load_path = os.path.join(self.processed_path, f"rerank_{split}.pkl")
        if not os.path.exists(load_path):
            return None
        with open(load_path, "rb") as f:
            data = pickle.load(f)
        logger.info(f"加载处理后的数据：{load_path}，样本数={len(data['request_ids'])}")
        return data

    def get_vocab_sizes_from_processed_data(self, split="train"):
        """从处理后的数据直接统计词表大小（排除填充值0）"""
        processed_data = self.process_data(split)
        vocab_sizes = {}
        for i, feat_name in enumerate(self.discrete_features):
            feat_vals = processed_data["discrete_feats"][:, :, i]
            max_val = np.max(feat_vals[feat_vals != 0])  # 排除0
            vocab_sizes[feat_name] = int(max_val)
            logger.info(f"特征 {feat_name} 的词表大小：{vocab_sizes[feat_name]}")
        return vocab_sizes

    def process_data(self, split="train"):
        """主数据处理流程：优先加载已处理数据，无则重新处理"""
        processed_data = self.load_processed_data(split)
        if processed_data is not None:
            return processed_data

        if split == "train":
            dates = config.TRAIN_DATES
        elif split == "test":
            dates = [config.TEST_DATE]
        else:
            raise ValueError(f"split必须是train/test，当前：{split}")

        # 1. 加载原始数据
        df_all = self.load_raw_all_stage_data(dates)

        # ============ 关键步骤：压缩高基特征（必须在分组筛选前）============
        df_all = self.compress_high_cardinality_features(df_all)
        # ============================================================

        user_seq_dict = self.load_user_seq_data(dates) if config.USE_USER_SEQ else None

        grouped = self.filter_and_group_data(df_all)
        processed_data = self.build_rerank_sequences(grouped, user_seq_dict)

        self.save_processed_data(processed_data, split)
        return processed_data

    def get_dataloader(self, split="train", batch_size=None):
        import torch
        from torch.utils.data import Dataset, DataLoader

        batch_size = batch_size or config.BATCH_SIZE
        processed_data = self.process_data(split)

        class RerankDataset(Dataset):
            def __init__(self, data):
                self.data = data

            def __len__(self):
                return len(self.data["request_ids"])

            def __getitem__(self, idx):
                return {
                    "discrete_feats": torch.from_numpy(self.data["discrete_feats"][idx]).to(torch.long),
                    "continuous_feats": torch.from_numpy(self.data["continuous_feats"][idx]).to(torch.float),
                    "labels": torch.from_numpy(self.data["labels"][idx]).to(torch.float),
                    "multi_labels": torch.from_numpy(self.data["multi_labels"][idx]).to(torch.float),
                    "masks": torch.from_numpy(self.data["masks"][idx]).to(torch.bool),
                    "user_seqs": torch.from_numpy(self.data["user_seqs"][idx]).to(torch.long),
                    "request_id": self.data["request_ids"][idx]
                }

        dataset = RerankDataset(processed_data)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=0,
            pin_memory=True if config.DEVICE.type == "cuda" else False
        )
        logger.info(f"{split} DataLoader构建完成：批次大小={batch_size}，总批次={len(dataloader)}")
        return dataloader

if __name__ == "__main__":
    loader = RerankDataLoader()
    train_loader = loader.get_dataloader("train")
    for batch in train_loader:
        print("批次示例：")
        print(f"discrete_feats shape: {batch['discrete_feats'].shape}")
        print(f"continuous_feats shape: {batch['continuous_feats'].shape}")
        print(f"labels shape: {batch['labels'].shape}")
        print(f"masks shape: {batch['masks'].shape}")
        break