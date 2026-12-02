# %% [code] {"jupyter":{"outputs_hidden":false}}
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')
import torch, gc
gc.collect()
torch.cuda.empty_cache() # 👈 强制清空显存碎片
#=========================================================
# os.environ['TF_FORCE_GPU_ALLOW_GROWTH']='true'

import math                         
#=======================================================
# !pip install webdataset livelossplot
# import webdataset as wds
import json
import re
import torch.nn as nn
import pandas as pd
# import tiktoken
import torch
import os
import glob
from datetime import datetime
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'
# 只让程序看到第 1 号显卡（即物理上的第 2 张卡）。此时程序里的 cuda:0 就是物理上的 cuda:1
# os.environ["CUDA_VISIBLE_DEVICES"] = "2" 
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

import torch
# 此时 torch 只能看到一张卡，默认就是你要的 cuda:1
from torch.utils.data import DataLoader, Dataset, IterableDataset, random_split
import logging
from rich.logging import RichHandler
# from livelossplot import PlotLosses
from torch.utils.tensorboard import SummaryWriter
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.net"
# os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
# 设置http超时
from transformers import AutoTokenizer

# import torch.distributed as dist
# import torch.multiprocessing as mp
# from torch.nn.parallel import DistributedDataParallel as DDP
# from torch.utils.data import DataLoader, DistributedSampler
# tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", use_fast=True)

# from mainScore import format_input, check_if_running, generate_model_scores, query_model, console
from rich.console import Console
console = Console()
# os.environ["MASTER_ADDR"] = "127.0.0.1"
# os.environ["MASTER_PORT"] = "12355"
# dist.init_process_group("nccl", rank=rank, world_size=world_size)
# device = torch.device(f"cuda:{rank}")
# torch.cuda.set_device(rank)
############################ MODEL CONFIG ##########################
# GPT_CONFIG_124M = {
#     "model": "gpt2",
#     "context_length": 1024,
#     "n_layers": 12,
#     "n_heads": 12,
#     "emb_dim": 768,
#     "drop_rate": 0.1,
#     "temperature": 0.7,
#     "vocab_size": 50260,
#     "qkv_bias": True
# }

# 2. 加载 Qwen2.5 的分词器（以 0.5B 版本为例，词表大小约 15 万）
# trust_remote_code=True 对于 Qwen 系列通常是必须的
tokenizer = AutoTokenizer.from_pretrained(
    # "/kaggle/input/datasets/mangzhang/qwen25tokenizer",
    "Qwen/Qwen2.5-0.5B-Instruct", 
    trust_remote_code=True,
    # local_files_onlu=True
)
eos_endoftext_id = tokenizer.encode("<|endoftext|>", add_special_tokens=False)[0]
eos_im_end_id = tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]


# # ✅ 正确写法
# im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
# im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
# eos_endoftext_id = tokenizer.eos_token_id

# # 校验，防止返回None
# if im_start_id is None or im_end_id is None:
#     raise ValueError("tokenizer 缺少 <|im_start|> 或者 <|im_end|>，检查tokenizer文件完整性")

qwen_vocab_size = len(tokenizer)# 通常是 151,646 或 151,936 左右
# ========== 固定 Qwen2.5 ChatML 标记ID ==========
# im_start_id = 151644
# im_end_id = 151645
# pad_token_id = 151643
# eos_endoftext_id = 151645

# qwen_vocab_size = 151646


GPT_CONFIG_124M = {
    "model": "gpt2",
    "context_length": 1024,
    "n_layers": 12,
    "n_heads": 12,
    "emb_dim": 768,
    "drop_rate": 0.1,
    "temperature": 0.7,
    "vocab_size": qwen_vocab_size,
    "qkv_bias": True
}

MODEL_CONFIGS = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}
model_name = "gpt2-small (124M)"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 3. 调整模型嵌入层大小，容纳新 token
NEW_CONFIG = GPT_CONFIG_124M.copy()
NEW_CONFIG.update(MODEL_CONFIGS[model_name])
############################ Tokenizer ##########################
#
# ############################ Tokenizer Gpt2##########################

# %% [code] {"jupyter":{"outputs_hidden":false}}
import torch

print("torch.cuda.is_available():", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"Each GPU {i}: {torch.cuda.get_device_name(i)}")

# %% [code] {"jupyter":{"outputs_hidden":false}}
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo  # Python 3.9+

CN_TZ = ZoneInfo("Asia/Shanghai")  # or timezone(timedelta(hours=8))

def dtcn(dt):
    if isinstance(dt, (int, float)):
        dt = datetime.fromtimestamp(dt, tz=timezone.utc)
    elif isinstance(dt, str):
        dt = datetime.fromisoformat(dt)  # handle Z
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)  # assume naive is UTC
    return dt.astimezone(CN_TZ)
print(dtcn(datetime.now()))

# %% [code] {"jupyter":{"outputs_hidden":false}}
# 如果你是在计算 API 费用或对接 ChatGPT，千万别用 GPT-2 的编码，必须用 tiktoken.get_encoding("cl100k_base")（对于更新的 GPT-4o 则是 o200k_base）。词表也变大了（cl100k_base 通常约 10 万级别）。
############################ FeedForward ############################
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            # 768 -> 3072
            nn.GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"])
            # 3072 -> 768
        )
    def forward(self, x):
        return self.layers(x)

# %% [code] {"jupyter":{"outputs_hidden":false}}
############################ LayerNorm ##############################
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))
        
    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift



############################
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, num_heads, dropout, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout_rate = dropout

    def forward(self, x, attention_mask=None, past_kv=None, past_len=None):
        b, num_tokens, _ = x.shape

        keys = self.W_key(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = self.W_value(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        # ---------- KV 拼接 ----------
        if past_kv is not None:
            past_k, past_v = past_kv
            keys = torch.cat([past_k, keys], dim=2)
            values = torch.cat([past_v, values], dim=2)
        new_kv = (keys, values)

        total_tokens = keys.shape[2]
        computed_past_len = total_tokens - num_tokens
        if past_len is not None:
            assert past_len == computed_past_len, \
                f"past_len 不一致: 传入 {past_len}, 实际 {computed_past_len}"
        past_len = computed_past_len

        # ---------- 可见性 mask（True = 可见） ----------
        causal_visible = torch.tril(
            torch.ones(num_tokens, total_tokens, dtype=torch.bool, device=x.device),
            diagonal=past_len,
        )  # [q_len, k_len]

        if attention_mask is not None:
            attention_mask = attention_mask.to(x.device)
            # 兜底：调用方只传当前 token 的 mask 时，前面补 1
            if attention_mask.shape[1] == num_tokens and past_len > 0:
                past_pad = torch.ones(
                    (b, past_len), dtype=attention_mask.dtype, device=x.device
                )
                attention_mask = torch.cat([past_pad, attention_mask], dim=1)
            pad_visible = attention_mask[:, None, None, :].bool()   # [B,1,1,total]
            attn_mask = causal_visible[None, None] & pad_visible    # [B,1,q,k]
        else:
            attn_mask = causal_visible[None, None]                  # [1,1,q,k]

        context_vec = F.scaled_dot_product_attention(
            queries, keys, values,
            attn_mask=attn_mask,
            dropout_p=self.dropout_rate if self.training else 0.0,
            is_causal=False,
        )

        context_vec = context_vec.transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)
        return context_vec, new_kv

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ############################ Transformer Block New ######################


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, attention_mask=None, past_kv=None, past_len=0):
        shortcut = x
        x = self.norm1(x)
        x, new_kv = self.att(
            x,
            attention_mask=attention_mask,
            past_kv=past_kv,
            past_len=past_len,   # ← 新增，关键
        )
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x, new_kv

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ############################ Transformer Block ######################


###############################
class GPT_MODEL(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, input_ids, attention_mask=None, labels=None,
                past_kv=None, use_cache=True, past_len=None):
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # ---------- 1. 计算 past_len（优先用显式传入，否则从 past_kv 兼容推导） ----------
        if past_len is None:
            past_len = 0
            if past_kv is not None and len(past_kv) > 0:
                first = past_kv[0]
                # 兼容 (k, v) 元组 或 单个 tensor
                k = first[0] if isinstance(first, (tuple, list)) else first
                past_len = k.shape[-2]  # 约定 [B, H, T, D]，T 在倒数第二维

        total_len = past_len + seq_len
        if total_len > self.cfg["context_length"]:
            raise ValueError(
                f"序列总长度 {total_len} 超过 context_length "
                f"{self.cfg['context_length']}；请在调用方截断。"
            )

        # ---------- 2. 位置编码：从 past_len 开始 ----------
        positions = torch.arange(past_len, total_len, device=device)
        tok_embeds = self.tok_emb(input_ids)
        pos_embeds = self.pos_emb(positions)
        x = self.drop_emb(tok_embeds + pos_embeds)

        # ---------- 3. attention_mask 统一成 [B, total_len]，全 1 表示可见 ----------
        #    这里只处理 padding；causal 由 TransformerBlock 内部负责
        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, total_len), dtype=torch.long, device=device
            )
        else:
            attention_mask = attention_mask.to(device)
            if attention_mask.dim() == 2 and attention_mask.shape[1] == seq_len and past_len > 0:
                # decode 时调用方只传了当前 token 的 mask，补齐 past 部分（全 1）
                past_mask = torch.ones(
                    (batch_size, past_len), dtype=attention_mask.dtype, device=device
                )
                attention_mask = torch.cat([past_mask, attention_mask], dim=-1)

        # ---------- 4. 逐层 forward ----------
        new_kv_list = []
        for i, block in enumerate(self.trf_blocks):
            past_layer_kv = past_kv[i] if past_kv is not None else None
            x, new_kv = block(
                x,
                attention_mask=attention_mask,
                past_kv=past_layer_kv,
                past_len=past_len,          # 显式传下去，供 block 构造 causal mask
            )
            if use_cache:
                new_kv_list.append(new_kv)

        x = self.final_norm(x)
        logits = self.out_head(x)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            valid_targets = shift_labels != -100
            if not valid_targets.any():
                raise ValueError("labels 全部为 -100；请检查 token ID 和 collate_fn")
            loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        output = {"logits": logits, "loss": loss}
        if use_cache:
            output["past_kv"] = new_kv_list
        return output

# %% [code] {"jupyter":{"outputs_hidden":false}}
# ############################ GPT MODEL ##########################



# ############ MODEL ############################

# %% [code] {"jupyter":{"outputs_hidden":false}}

model = GPT_MODEL(NEW_CONFIG)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model.eval()
model.to(device)

# %% [code] {"jupyter":{"outputs_hidden":false}}
############################Prepare Data############################

def collate_fn(batch):
    texts = []
    for item in batch:
        elem = item[0]
        if isinstance(elem, str):
            texts.append(elem.strip())
        else:
            # 不是字符串，按需处理
            print(f"警告：item[0] 类型是 {type(elem)}，内容：{elem}")
            texts.append("")

    # texts = [item[0].strip() for item in batch]
    # 只在初始化时设置一次
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side="right"
    tokenizer.padding_side="right"
    batch_enc = tokenizer(
        texts,
        truncation=True,
        # truncation_side="left",
        max_length=1024,
        padding=True,
        return_tensors="pt"
    ) # 输出input_ids ， attention_mask
   
    input_ids = batch_enc["input_ids"]
    attention_mask = batch_enc["attention_mask"]
    
    labels = input_ids.clone()
    # labels[labels == tokenizer.pad_token_id] = -100
    labels[attention_mask == 0] = -100

    # HF 内部会移位这个移位取消
    # labels = torch.cat([   
    #     labels[:, 1:],
    #     torch.full((labels.size(0), 1), -100, dtype=torch.long)],
    #     dim=1)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }

############################Prepare Data Baike Doubao ############################
def collate_fn_baike(batch):
    # 取当前batch最大长度做padding
    max_len = max(len(x["input_ids"]) for x in batch)

    input_ids_list = []
    attn_mask_list = []
    labels_list = []

    pad_id = tokenizer.pad_token_id

    for sample in batch:
        ids = sample["input_ids"]
        mask = sample["attention_mask"]
        lab = sample["labels"]

        pad_num = max_len - len(ids)
        ids += [pad_id] * pad_num
        mask += [0] * pad_num
        lab += [-100] * pad_num

        input_ids_list.append(ids)
        attn_mask_list.append(mask)
        labels_list.append(lab)

    return {
        "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
        "attention_mask": torch.tensor(attn_mask_list, dtype=torch.long),
        "labels": torch.tensor(labels_list, dtype=torch.long)
    }

# %% [code] {"jupyter":{"outputs_hidden":false}}
import torch
from torch.utils.data import Dataset, DataLoader


################ CN Literal Dataset #######################

class SingleFileTextDataset(Dataset):
    def __init__(self, file_path, chunk_size=1000):
        # self.tokenizer = tokenizer
        with open(file_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
        # 切分成一个个 chunk 列表
        self.chunks = [raw_text[i:i+chunk_size] for i in range(0, len(raw_text), chunk_size)]
        # 过滤掉太短的
        # self.chunks = [c for c in self.chunks if len(c.strip()) > 10]
        
    def __len__(self):
        return len(self.chunks)
        
    def __getitem__(self, idx):
        return (self.chunks[idx],)
        # enc = self.tokenizer(text, add_special_tokens=False)
        # return {
        #     "input_ids": enc["input_ids"],
        #     "attention_mask": [1]*len(enc["input_ids"])
        # }


################ Baike Dataset Kimi #######################


################## Baike dataset Doubao #############################
class PretrainDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer):
        self.data = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    self.data.append(item)
                except Exception as e:
                    print(f"跳过坏行{idx+1}: {e}")
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        title = row.get("title", "").strip()
        desc = row.get("desc", "").strip()
        answer = row.get("answer", "").strip()
        category = row.get("category", "")
        # 自由拼接文本，你可以自己调整格式
        text = f"【分类】{category}\n【问题】{title}\n{desc}\n【回答】{answer}"
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=1024,
            add_special_tokens=False
        )
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        # 预训练labels直接等于input_ids，全部参与loss
        labels = input_ids.copy()
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

###############################################
# 1. 实例化整个 Dataset
full_dataset = SingleFileTextDataset("/kaggle/input/datasets/mangzhang/allchineseliteralcleadfull2/allcnliteralCleanedFull.txt")
# full_dataset = PretrainDataset("/kaggle/input/datasets/mangzhang/dataset/pretrain_body_clean.txt", tokenizer) 
total_size = len(full_dataset) # 比如 2918

# 2. 计算切分点
train_size = int(total_size * 0.8)
val_size = int(total_size * 0.1)
# test_size 就是剩下的 10%

# 3. 你完全可以像切列表一样切 Dataset！（因为底层数据是 List）
train_dataset = torch.utils.data.Subset(full_dataset, range(0, train_size))
val_dataset = torch.utils.data.Subset(full_dataset, range(train_size, train_size + val_size))
test_dataset = torch.utils.data.Subset(full_dataset, range(train_size + val_size, total_size))

# 4. 直接扔进 DataLoader
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)

# %% [code] {"jupyter":{"outputs_hidden":false}}
#Qwen 单卡保存断点
CKPT_DIR = "/kaggle/working/ckpt"
ckpt_root = CKPT_DIR
IS_DDP = False
# ---------- 保存 ----------
def save_ckpt(model, optimizer, scheduler, gstep, epoch, step_in_epoch, path, extra, with_optim=True, IS_DDP=False):
    import os
    import torch
    import random
    import numpy as np

    # 统一取底层模型
    if IS_DDP:
        unwrapped = model.module
    else:
        unwrapped = model

    model_sd = unwrapped.state_dict()
    print(f"📌 准备保存，模型state_dict key数量：{len(model_sd)}") # 加这一行打印！

    os.makedirs(path, exist_ok=True)
    torch.save(model_sd, os.path.join(path, "cnLiteral.pth"))

    if with_optim:
        trainer_state = {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "gstep": gstep,
            "epoch": epoch,
            "step_in_epoch": step_in_epoch,
            "extra": extra,
            "rng": {
                "py": random.getstate(),
                # "np": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            }
        }
        torch.save(trainer_state, os.path.join(path, "trainer_state.pt"))
    print(f"✅ 保存完成：{path}")
# ---------- 构建 + 恢复 ----------
def build_model(base_weight_path, resume_dir):
    model = GPT_MODEL(NEW_CONFIG)
    if resume_dir is not None:
        # 断点续训
        ckpt_model_file = os.path.join(resume_dir, "cnLiteral.pth")
        print(f"🔄 断点续训，加载权重：{ckpt_model_file}")
        state = torch.load(ckpt_model_file, map_location="cpu", weights_only=False)
        model.load_state_dict(state)
    elif base_weight_path is not None:
        # 加载基座预训练权重
        print(f"🔄 加载基座权重文件：{base_weight_path}")
        state = torch.load(base_weight_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state)
    else:
        # 全新从零训练，随机初始化
        print("🆕 全新训练，随机初始化模型参数，不加载权重文件")
    return model

def restore_trainer(resume_dir, optimizer, scheduler, device):
    # 新增：没有断点目录，直接返回初始值
    if resume_dir is None:
        print("🔄 resume_dir is None，全新训练，不从断点恢复")
        return 0, 0, 0, float("inf")
    print(f"🔄 resume_dir: {resume_dir}")
    f = os.path.join(resume_dir, "trainer_state.pt")
    if not os.path.exists(f):
        return 0, 0, 0, float("inf")
    st = torch.load(f, map_location=device, weights_only=False)
    optimizer.load_state_dict(st["optimizer"])
    scheduler.load_state_dict(st["scheduler"])
    r = st["rng"]
    random.setstate(r["py"]); np.random.set_state(r["np"])
    torch.set_rng_state(r["torch"])
    if r["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(r["cuda"])
    print(f"🔄 resume: epoch={st['epoch']} gstep={st['gstep']}")
    return st["gstep"], st["epoch"], st["step_in_epoch"], (st.get("extra", {}) or {}).get("best", float("inf"))

# %% [code] {"jupyter":{"outputs_hidden":false}}
#Doubao 优化loss
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import math
import torch
from torch.utils.data import DataLoader
from datetime import datetime


def train_dataTxt(model, device, train_dataset, resume_dir=None, local_rank=0):
    epochs = 5
    accum = 16

    train_dataloader = DataLoader(
       train_dataset,
       batch_size=1,
       shuffle=True,
       collate_fn=collate_fn,
    )

    # total_steps：【参数更新总步数】= 总batch / 累积数 * epoch
    total_update_steps  = math.ceil(len(train_dataloader) / accum) * epochs
    warmup_steps = max(100,min(200, total_update_steps // 10))
    cosine_steps = max(1, total_update_steps - warmup_steps)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.1 )
    warmup_sched = LinearLR(optimizer, start_factor=0.001, end_factor=1.0, total_iters=warmup_steps)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=cosine_steps, eta_min=1e-6)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_sched, cosine_sched],
        milestones=[warmup_steps]
    )

    # ========== 断点恢复：拿到gstep（全局更新步数）、start_epoch、step_in_epoch、best_val ==========
    gstep, start_epoch, step_in_epoch, best_val_loss = restore_trainer(resume_dir, optimizer, scheduler, device)
    model.train()
    start_time = datetime.now()
    # save_onetime=True
    print("Training start....\n")

    for epoch in range(start_epoch, epochs):
        step_in_epoch = 0   # epoch内batch计数（每个epoch重置）
        if IS_DDP:
            train_sampler.set_epoch(epoch)

        for batch_idx, batch in enumerate(train_dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs["loss"]
            # 梯度累积：loss要除以accum
            loss = loss / accum
            loss.backward()

            # 达到累积步数，才更新参数、步进scheduler
            if (batch_idx + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                gstep += 1  # ✅ 全局【更新步数】+1，这个就是给scheduler用的gstep
                # save_onetime = False
                # ========== 日志、保存、验证 都用 gstep ==========
                if (batch_idx + 1) % 20 == 0:
                    print(f"Time now is ---- , {datetime.now()} , Train Loss: {loss.item()*accum:.4f}, outputs[loss].item() Loss: {outputs['loss'].item():.4f}")
                    print(f"*********** epoch={epoch}  lr={optimizer.param_groups[0]['lr']:.2e}  **************")
                    print(f"========== 第 gstep:{gstep} 轮训练完成！ TimeSpend {datetime.now() - start_time}==========")
  
            step_in_epoch += 1

        print(f"****&&&&&&&&&&&&& 第 epoch: {epoch} 轮训练彻底完成！ TimeSpend {datetime.now() - start_time} &&&&&&&&&&&&&&&&&****")

# %% [code]



# %% [code] {"jupyter":{"outputs_hidden":false}}
########################### OLD ##############################

from torch.optim.lr_scheduler import CosineAnnealingLR


def train_dataTxt11():
    epochs = 4
    accum = 16

    train_dataloader = DataLoader(
       train_dataset, 
       batch_size=2, 
       shuffle=True, 
       collate_fn=collate_fn,
       # max_length=GPT_CONFIG_124M["context_length"],
       # stride=GPT_CONFIG_124M["context_length"]
    
    )
    total_steps  = math.ceil(len(train_dataloader) / accum) * epochs

    warmup = min(200, total_steps // 10)
    
    def lr_lambda(s):
        if s < warmup:
            return (s + 1) / warmup
        p = min(1.0, (s - warmup) / max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))   # 衰减到峰值的 10%
    

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.1 )
    # scheduler = CosineAnnealingLR(optimizer, T_max=2500, eta_min=1e-6) #eta_min 是**最小学习率**，必须 ≤ 初始 lr
    model.train()
    start_time = dtcn(datetime.now())
    
    warmup_steps = max(1, min(200, total_steps // 10))
    cosine_steps = max(1, total_steps - warmup_steps)     # ✅ 不再写死 2500
    warmup_sched = LinearLR(optimizer, start_factor=0.001, end_factor=1.0, total_iters=warmup_steps)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=cosine_steps, eta_min=1e-6)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_sched, cosine_sched],
        milestones=[warmup_steps]
    )
    print("Traing start....\n")
    for epoch in range(epochs):
        for step, batch in enumerate(train_dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            # loss = calc_loss_batch( 
            #     step, batch, model, device 
            # ) 
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) #梯度下降裁剪
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            # plot_chart(loss.item(), epoch)
            if step % 20 == 0:
                print(f"Time now is ---- , {dtcn(datetime.now())} , Train Loss: {loss.item():.4f}")
                
                print(f"*********** Loss={loss.item():.4f}  lr={optimizer.param_groups[0]['lr']:.2e}  **************")
                
                print(f"========== 第 Step:{step} 轮训练完成！ TimeSpend {dtcn(datetime.now()) - start_time}==========")
        print(f"****&&&&&&&&&&&&& 第 epoch: {epoch} 轮训练彻底完成！ TimeSpend {dtcn(datetime.now()) - start_time} &&&&&&&&&&&&&&&&&****")

# %% [code] {"jupyter":{"outputs_hidden":false}}
############################Log status############################
# 1. 创建 Logger
logger = logging.getLogger("mainFineTune")
logger.setLevel(logging.INFO)

# 2. 终端 Handler（Rich 负责好看，带时间戳）
console_handler = RichHandler(show_time=True, rich_tracebacks=True)
# 注意：RichHandler 的时间格式也由 datefmt 控制
console_handler.setFormatter(logging.Formatter("%(message)s", datefmt="%Y-%m-%d %H:%M:%S"))

# 3. 文件 Handler（标准格式，带时间戳）
file_handler = logging.FileHandler("app.log", mode="a", encoding="utf-8")
file_formatter = logging.Formatter(
    # 👇 asctime 会自动读取 datefmt 的格式
    "%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
file_handler.setFormatter(file_formatter)

# 4. 挂载
logger.addHandler(console_handler)
logger.addHandler(file_handler)


########################Tensorboard chart########################

# %% [code] {"jupyter":{"outputs_hidden":false}}


# %% [code] {"jupyter":{"outputs_hidden":false}}
# 豆包双卡保存断点
import os
import random
import numpy as np
import torch

CKPT_DIR = "/kaggle/working/ckpt"

# ---------- 保存 ----------
def save_ckpt_DOUBAO(model, optimizer, scheduler, gstep, epoch, step_in_epoch,
                   path, extra=None, with_optim=True, local_rank=0):
    # DDP：仅rank0执行保存，防止多进程并发写文件损坏
    if local_rank != 0:
        return
    os.makedirs(path, exist_ok=True)
    # unwrap DDP model，拿到原始model
    unwrapped = model.module if hasattr(model, "module") else model
    # 全参数：直接保存完整state_dict，不再过滤.lora
    model_sd = unwrapped.state_dict()
    torch.save(model_sd, os.path.join(path, "cnLiteral.pth"))

    if with_optim:
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.save({
            "gstep": gstep, "epoch": epoch, "step_in_epoch": step_in_epoch,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": {
                "py": random.getstate(),
                "np": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": cuda_rng,
            },
            "extra": extra or {},
        }, os.path.join(path, "trainer_state.pt"))
    print(f"  💾 saved → {path} (gstep={gstep})")


# ---------- 构建 + 恢复 ----------
def build_model_DOUBAO(base_weight_path, resume_dir=None):
    model = GPT_MODEL(NEW_CONFIG)
    # 加载原始基座权重
    model.load_state_dict(torch.load(base_weight_path, map_location="cpu", weights_only=True), strict=True)
    print("✅ base 加载完成")

    # ========= 重点：全参数训练，删掉 apply_lora_to_model =========
    # apply_lora_to_model(model, rank=rank, alpha=alpha)

    if resume_dir and os.path.exists(os.path.join(resume_dir, "cnLiteral.pth")):
        sd = torch.load(os.path.join(resume_dir, "cnLiteral.pth"), map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(sd, strict=True)
        # 全参数断点续训，严格匹配，不允许key缺失/多余
        if missing or unexpected:
            raise RuntimeError(f"权重不匹配\nmissing:{missing[:5]}\nunexpected:{unexpected[:5]}")
        print(f"✅ 模型断点恢复完成 ({len(sd)} 个张量)")
    return model


def restore_trainer_DOUBAO(resume_dir, optimizer, scheduler, device):
    f = os.path.join(resume_dir, "trainer_state.pt")
    if not os.path.exists(f):
        return 0, 0, 0, float("inf")
    st = torch.load(f, map_location=device, weights_only=True)
    optimizer.load_state_dict(st["optimizer"])
    scheduler.load_state_dict(st["scheduler"])

    r = st["rng"]
    random.setstate(r["py"])
    np.random.set_state(r["np"])
    torch.set_rng_state(r["torch"])

    # 卡数一致才恢复cuda随机状态，避免单双卡切换报错
    if r["cuda"] and torch.cuda.is_available() and len(r["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(r["cuda"])
    print(f"🔄 resume: epoch={st['epoch']} gstep={st['gstep']}")
    return st["gstep"], st["epoch"], st["step_in_epoch"], st["extra"].get("best", float("inf"))

# %% [code] {"jupyter":{"outputs_hidden":false}}
############################评估模式############################


############################SAVE MODEL############################
import re
def save_model():
    
 # 1. 获取当前时间戳（比如 20261113_153022）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    file_name = f"baseModel_cnLiteralFlashAttKV3.pth"
    # 或者如果你想把原来的 CHOOSE_MODEL 恢复：
    # file_name = f"{re.sub(r'[ ()]', '', model_name)}_sft.pth"
    if os.path.exists(file_name):
        os.remove(file_name)
        print(f"旧的 {file_name} 已删除。")
    else:
        print(f"{file_name} 不存在，无需删除。")
    torch.save(model.state_dict(), file_name)
    print(f"Model saved to {file_name}")

    logger.info(f"Model saved to {file_name}")
    # 保存
    # torch.save({
    #     "model_state": model.state_dict(),
    #     "config": GPT_CONFIG_124M,          # 必须存！否则重建不出结构
    # }, "model_checkpoint.pt")




##########################MAIN############################

# 按装订区域中的绿色按钮以运行脚本。
if __name__ == '__main__':
    # logger.info("Starting the prepare data...")
    # prepare_data()
    logger.info("Starting the train data...")
    console.print("Training data...", style='blue')
    train_dataTxt(model, device, train_dataset)

    logger.info("Starting the save model...")
    save_model()



###################lora sft #######################

##Train sft lora test kv

import torch
import torch.nn as nn
import math
import json
import os
from torch.utils.data import Dataset, DataLoader
from functools import partial




# ===================== 2. LoRA 核心类 =====================
class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank=8, alpha=16):
        super().__init__()
        self.scaling = alpha / rank
        # A 矩阵用正态分布初始化，必须非常小
        self.A = nn.Parameter(torch.randn(in_dim, rank) * 0.001)
        # B 矩阵初始化为 0
        self.B = nn.Parameter(torch.zeros(rank, out_dim))

    def forward(self, x):
        return (x @ self.A @ self.B) * self.scaling

class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank=8, alpha=16):
        super().__init__()
        self.linear = linear
        # 冻结原始权重
        for param in self.linear.parameters():
            param.requires_grad = False
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)

    def forward(self, x):
        return self.linear(x) + self.lora(x)

# 递归替换模型中所有的 Linear 层
# def apply_lora_to_model(model, rank=8, alpha=16):
#     for name, module in model.named_children():
#         if isinstance(module, nn.Linear):
#             setattr(model, name, LinearWithLoRA(module, rank, alpha))
#         elif isinstance(module, (nn.ModuleList, nn.Sequential)):
#             apply_lora_to_model(module, rank, alpha)
#         else:
#             apply_lora_to_model(module, rank, alpha)
#     return model


def apply_lora_to_model(model, rank=8, alpha=16, exclude=("out_head")):
    for name, module in model.named_children():
        if isinstance(module, nn.Linear) and name not in exclude:
            setattr(model, name, LinearWithLoRA(module, rank, alpha))
        else:
            apply_lora_to_model(module, rank=rank, alpha=alpha, exclude=exclude)
    return model


    
# ===================== 3. Dataset 与 Collate =====================
class SFTDataset(Dataset):
    def __init__(self, json_path, tokenizer):
        with open(json_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        # self.allowed_special = {"<|persona|>", "<|user|>", "<|bot|>", "<|endoftext|>"}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        sys_msg = item.get("system", "你是一个历史专家")
        user_msg = item.get("instruction", "")
        bot_msg = item.get("output", "")

        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": bot_msg},

        ]
        
        # text = f"<|persona|>{sys_msg}<|user|>{user_msg}<|bot|>{bot_msg}<|endoftext|>"
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        ids = self.tokenizer.encode(text)
        return torch.tensor(ids, dtype=torch.long)

def collate_fn_sft(batch, tokenizer):
    pad_id = tokenizer.pad_token_id
    max_len = min(max(len(ids) for ids in batch), 512)
    padded_ids, masks, labels = [], [], []
    for ids in batch:
        ids = ids[:max_len]
        seq_len = len(ids)
        pad_len = max_len - seq_len
        padded = ids.tolist() + [pad_id] * pad_len
        mask = [1] * seq_len + [0] * pad_len
        label = [-100] * max_len

        text = tokenizer.decode(ids, skip_special_tokens=False)
        marker = "<|im_start|>assistant\n"
        pos = text.rfind(marker)
        if pos != -1:
            ans_start_char = pos + len(marker)
            ans_end_char = text.find("<|im_end|>", ans_start_char)
            if ans_end_char == -1:
                ans_end_char = len(text)

            prefix = text[:ans_start_char]
            answer = text[ans_start_char:ans_end_char]
            prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
            answer_ids = tokenizer.encode(answer, add_special_tokens=False)
            im_end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
            s = len(prefix_ids)
            e = s + len(answer_ids) + len(im_end_ids)
            for k in range(max(s, 1), min(e, seq_len)):
                # forward compares logits[:, :-1] with labels[:, 1:]
                label[k] = ids[k].item()
        padded_ids.append(padded)
        masks.append(mask)
        labels.append(label)

    return {
        "input_ids": torch.tensor(padded_ids, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long)
    }



# ===================== 4. 训练主函数 =====================
#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_lora(json_path, base_weight_path, tokenizer, IS_DDP=False, local_rank=0):
    model = GPT_MODEL(NEW_CONFIG)
    model.load_state_dict(torch.load(base_weight_path, map_location="cpu"), strict=False)
    print("✅ 基础模型加载完成")
    if IS_DDP:
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    apply_lora_to_model(model, rank=8, alpha=16, exclude=("out_head"))
    model.to(device)
    if IS_DDP:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    model.train()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ LoRA 挂载完成，可训练参数量: {trainable_params:,}")

    dataset = SFTDataset(json_path, tokenizer)
    # DDP 一定要 DistributedSampler
    if IS_DDP:
        train_sampler = DistributedSampler(dataset)
        dataloader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=partial(collate_fn_sft, tokenizer=tokenizer), sampler=train_sampler)
    else:
        dataloader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=partial(collate_fn_sft, tokenizer=tokenizer))

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=1000, eta_min=3e-5)
    num_epochs = 100
    grad_accum_steps = 16  # 原来的accuracy，改名避免歧义
    start_time = datetime.now()
    for epoch in range(num_epochs):
        if IS_DDP:
            train_sampler.set_epoch(epoch)
        total_loss = 0.0
        for step, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # ========= 训练：不要传 use_cache / past_kv =========
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs["loss"]

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"⚠️ Step {step} Loss NaN/Inf，跳过")
                optimizer.zero_grad()
                continue

            loss = loss / grad_accum_steps  # 梯度累积归一化
            loss.backward()

            if (step + 1) % grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            total_loss += loss.item() * grad_accum_steps
            if (step + 1) % 50 == 0:
                print(f"Epoch {epoch+1}, Step {step}, Loss: {loss.item() * grad_accum_steps:.4f}")
                print(f"Time now: {datetime.now()}")
                print(f"Time spend: {datetime.now() - start_time}")

        if (len(dataloader) % grad_accum_steps) != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        avg_loss = total_loss / len(dataloader)
        print(f"========== Epoch {epoch+1} 完成，平均 Loss: {avg_loss:.4f} ==========")

    # 只 rank0 保存
    if not IS_DDP or local_rank == 0:
        if IS_DDP:
            raw_model = model.module
        else:
            raw_model = model
        lora_state = {k: v for k, v in raw_model.state_dict().items() if "lora" in k}
        torch.save(lora_state, "lora_sft_weights100eponKV2.pth")
        print("🎉 LoRA 权重已保存 lora_sft_weights100eponKV2.pth")
        print(f"Time spend total: {datetime.now() - start_time}")
        
        
#######################测试代码=====================
# no kv cache slow
import torch

def load_model_with_lora(base_model_path, lora_path, rank=8):
    model = GPT_MODEL(NEW_CONFIG)

    base_weights = torch.load(base_model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(base_weights, strict=True)
    print("✅ 基础模型加载完成")

    model = apply_lora_to_model(model, rank=rank, alpha=16, exclude=("out_head",))

    lora_weights = torch.load(lora_path, map_location="cpu", weights_only=True)
    model.load_state_dict(lora_weights, strict=False)
    print("✅ LoRA 微调权重挂载完成")

    model.to(device)
    model.eval()
    return model
# # 使用：
# config = GPT_CONFIG_124M
# model = load_model_with_lora("/kaggle/working/CNLiteral4PLr3e4.pth", "/kaggle/working/lora_sft_weights10epon.pth", NEW_CONFIG)

#######################################################################################
# def generate_text(model, prompt, max_new_tokens=50):
#     # 编码时记得带上特殊 Token
#     input_ids = tokenizer.encode(prompt, allowed_special={"<|persona|>", "<|user|>", "<|bot|>"})
#     input_tensor = torch.tensor([input_ids]).to(device)
    
#     for _ in range(max_new_tokens):
#         with torch.no_grad():
#             idx_cond = input_tensor[:, -1024:]
#             outputs = model(input_ids=idx_cond)
#             logits = outputs["logits"][:, -1, :] / 0.4
            
#             # Top-K 过滤
#             top_logits, _ = torch.topk(logits, 50)
#             logits[logits < top_logits[:, -1]] = float('-inf')
            
#             probas = torch.softmax(logits, dim=-1)
#             next_token = torch.multinomial(probas, num_samples=1)
            
#             input_tensor = torch.cat([input_tensor, next_token], dim=-1)
            
#             if next_token.item() in (eos_endoftext_id, eos_im_end_id): # 遇到 <|endoftext|> 停止
#                 break
                
#     return tokenizer.decode(input_tensor[0].tolist())

# Doubao 测试对话


def generate_raw(
    model,
    tokenizer,
    prompt,
    max_new_tokens=512,
    temperature=0.2,
    ctx_len=1024,
    top_k=50,
    top_p=0.9,
    repetition_penalty=1.1,
):
    model.eval()
    device = next(model.parameters()).device
    input_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    prompt_len = input_ids.shape[1]

    if prompt_len > ctx_len:
        input_ids = input_ids[:, -ctx_len:]
        prompt_len = input_ids.shape[1]

    max_new_tokens = min(max_new_tokens, ctx_len - prompt_len)
    if max_new_tokens <= 0:
        return ""

    stop_ids = {
        token_id
        for token_id in (
            tokenizer.eos_token_id,
            eos_endoftext_id,
            eos_im_end_id,
            getattr(tokenizer, "pad_token_id", None),
        )
        if token_id is not None
    }
    generated = []

    def sample_next(logits, generated_ids):
        logits = logits.float().clone()

        if repetition_penalty != 1.0 and generated_ids:
            unique_ids = torch.tensor(
                list(set(generated_ids)),
                dtype=torch.long,
                device=logits.device,
            )
            scores = logits[0, unique_ids]
            logits[0, unique_ids] = torch.where(
                scores < 0,
                scores * repetition_penalty,
                scores / repetition_penalty,
            )

        if temperature <= 0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        logits = logits / temperature

        if top_k > 0:
            k = min(top_k, logits.shape[-1])
            top_values = torch.topk(logits, k=k, dim=-1).values[:, -1:]
            logits = logits.masked_fill(logits < top_values, float("-inf"))

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            remove = cumulative_probs > top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            logits = logits.masked_fill(
                remove.scatter(1, sorted_indices, remove),
                float("-inf"),
            )

        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    with torch.no_grad():
        out = model(input_ids, use_cache=True)
        logits = out["logits"][:, -1, :]
        past_kv = out["past_kv"]

        for step in range(max_new_tokens):
            next_id = sample_next(logits, generated)
            if next_id.item() in stop_ids:
                break
            generated.append(next_id.item())

            if step == max_new_tokens - 1:
                break

            out = model(next_id, past_kv=past_kv, use_cache=True)
            logits = out["logits"][:, -1, :]
            past_kv = out["past_kv"]

    return tokenizer.decode(generated, skip_special_tokens=True).strip()

# 使用示例
# model = GPT_MODEL(NEW_CONFIG).to(device)
# 加载原始基座权重，不要load lora
# raw_weight = torch.load("CNLiteral4PLr3e4.pth", map_location=device)
# model.load_state_dict(raw_weight)

if __name__ == "__main__":
    print("===== 手搓模型 - LoRA 对话推理（KV Cache） =====")
    base_model_path = "/kaggle/working/cnLiteralFlashAttKV.pth"
    model = load_model_with_lora(
        base_model_path=base_model_path,
        lora_path="/kaggle/working/lora_sft_weights100eponKV.pth",
        rank=8,
    )
    chat_history = [
        {"role": "system", "content": "你是一个历史专家"}
    ]

    while True:
        q = input("你：")
        if q == "exit":
            break
        if not q.strip():
            continue

        chat_history.append({"role": "user", "content": q})
        prompt = tokenizer.apply_chat_template(
            chat_history,
            tokenize=False,
            add_generation_prompt=True,
        )
        res = generate_raw(
            model,
            tokenizer,
            prompt,
            max_new_tokens=512,
            temperature=0.2,
            ctx_len=1024,
            top_k=50,
            top_p=0.9,
            repetition_penalty=1.1,
        )
        chat_history.append({"role": "assistant", "content": res})
        print("模型：", res)
# 测试代码=====================