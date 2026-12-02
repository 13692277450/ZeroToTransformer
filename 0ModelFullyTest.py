# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-29T03:46:32.954594Z","iopub.execute_input":"2026-11-29T03:46:32.955227Z","iopub.status.idle":"2026-11-29T03:46:45.044884Z","shell.execute_reply.started":"2026-11-29T03:46:32.955204Z","shell.execute_reply":"2026-11-29T03:46:45.044161Z"}}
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

# %% [code] {"execution":{"iopub.status.busy":"2026-11-29T03:46:45.045862Z","iopub.execute_input":"2026-11-29T03:46:45.046482Z","iopub.status.idle":"2026-11-29T03:46:45.088183Z","shell.execute_reply.started":"2026-11-29T03:46:45.046435Z","shell.execute_reply":"2026-11-29T03:46:45.087502Z"}}
import torch

print("torch.cuda.is_available():", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"Each GPU {i}: {torch.cuda.get_device_name(i)}")


# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-29T03:46:45.090494Z","iopub.execute_input":"2026-11-29T03:46:45.090788Z","iopub.status.idle":"2026-11-29T03:46:45.097184Z","shell.execute_reply.started":"2026-11-29T03:46:45.090757Z","shell.execute_reply":"2026-11-29T03:46:45.096385Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-29T03:46:45.098573Z","iopub.execute_input":"2026-11-29T03:46:45.098902Z","iopub.status.idle":"2026-11-29T03:46:45.114378Z","shell.execute_reply.started":"2026-11-29T03:46:45.098880Z","shell.execute_reply":"2026-11-29T03:46:45.113854Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-29T03:46:45.115302Z","iopub.execute_input":"2026-11-29T03:46:45.115856Z","iopub.status.idle":"2026-11-29T03:46:45.128335Z","shell.execute_reply.started":"2026-11-29T03:46:45.115834Z","shell.execute_reply":"2026-11-29T03:46:45.127761Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-29T03:46:45.129263Z","iopub.execute_input":"2026-11-29T03:46:45.129644Z","iopub.status.idle":"2026-11-29T03:46:45.143610Z","shell.execute_reply.started":"2026-11-29T03:46:45.129622Z","shell.execute_reply":"2026-11-29T03:46:45.142794Z"}}
# ############################ MultiHeadAttention ######################
# 原版可以运行的版本保留
# class MultiHeadAttention(nn.Module):
#     def __init__(self, d_in, d_out, context_length, num_heads, dropout, qkv_bias=False):
#         super().__init__()
#         assert (d_out % num_heads == 0), \
#             "d_out must be divisible by num_heads"
#         self.d_out = d_out
#         self.num_heads = num_heads
#         self.head_dim = d_out // num_heads
#         self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
#         self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
#         self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
#         self.out_proj = nn.Linear(d_out, d_out)
#         self.dropout = nn.Dropout(dropout)
#         self.register_buffer(
#             "mask",
#             torch.triu(torch.ones(context_length, context_length),
#                     diagonal=1)
#         )
#     def forward(self, x, attention_mask=None, past_kv=None):
#         b, num_tokens, d_in = x.shape
#         keys = self.W_key(x)
#         values = self.W_value(x)
#         queries = self.W_query(x)
#         keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
#         values = values.view(b, num_tokens, self.num_heads, self.head_dim)
#         queries = queries.view(
#             b, num_tokens, self.num_heads, self.head_dim
#         )
#         keys = keys.transpose(1,2)
#         queries = queries.transpose(1,2)
#         values = values.transpose(1,2)

#         # ========= KV缓存：拼接历史K、V =========
#         if past_kv is not None:
#             past_k, past_v = past_kv
#             keys = torch.cat([past_k, keys], dim=2)
#             values = torch.cat([past_v, values], dim=2)
#         new_kv = (keys, values)

#         attn_scores = queries @ keys.transpose(2,3)
#         total_tokens = keys.shape[2]
#         past_len = total_tokens - num_tokens

#         # ========= 关键修复：因果掩码只取对应行 =========
#         # past_len=0时退化为原来的全量掩码
#         mask_bool = self.mask.bool()[past_len:past_len + num_tokens, :total_tokens]

#         attn_scores.masked_fill_(mask_bool, -torch.inf)
#         if attention_mask is not None:
#             extended_mask = attention_mask[:,None, None,:]
#             attn_scores = attn_scores.masked_fill(extended_mask == 0, -torch.inf)

#         attn_weights = torch.softmax(
#             attn_scores / keys.shape[-1]**0.5, dim=-1
#         )
        
#         context_vec = (attn_weights @ values).transpose(1,2)
#         context_vec = context_vec.contiguous().view(
#             b, num_tokens, self.d_out
#         )
#         context_vec = self.out_proj(context_vec)
#         return context_vec, new_kv       
        
# ############################ CausalAttention ######################

# %% [code] {"execution":{"iopub.status.busy":"2026-11-29T03:46:45.144754Z","iopub.execute_input":"2026-11-29T03:46:45.145157Z","iopub.status.idle":"2026-11-29T03:46:45.162059Z","shell.execute_reply.started":"2026-11-29T03:46:45.145135Z","shell.execute_reply":"2026-11-29T03:46:45.161449Z"}}
# ############################ MultiHeadAttention ######################
# #  转换为flashAttention
# import torch.nn.functional as F

# class MultiHeadAttention(nn.Module):
#     def __init__(self, d_in, d_out, context_length, num_heads, dropout, qkv_bias=False):
#         super().__init__()
#         assert (d_out % num_heads == 0), \
#             "d_out must be divisible by num_heads"
#         self.d_out = d_out
#         self.num_heads = num_heads
#         self.head_dim = d_out // num_heads
#         self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
#         self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
#         self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
#         self.out_proj = nn.Linear(d_out, d_out)
#         self.dropout_rate = dropout  # ✅ 存数值，不是 nn.Dropout

#     def forward(self, x, attention_mask=None, past_kv=None):
#         b, num_tokens, d_in = x.shape

#         keys = self.W_key(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
#         values = self.W_value(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
#         queries = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

#         # ========= KV 缓存拼接 =========
#         if past_kv is not None:
#             past_k, past_v = past_kv
#             keys = torch.cat([past_k, keys], dim=2)
#             values = torch.cat([past_v, values], dim=2)
#         new_kv = (keys, values)

#         total_tokens = keys.shape[2]
#         past_len = total_tokens - num_tokens

#         # ========= 构建因果掩码（True = 遮挡） =========
#         # 形状: (num_tokens, total_tokens)，上三角遮挡
#         causal_mask = torch.ones(
#             num_tokens, total_tokens, dtype=torch.bool, device=x.device
#         )
#         causal_mask = torch.triu(causal_mask, diagonal=past_len + 1)

#         # 合并 padding 掩码
#         if attention_mask is not None:
#             # attention_mask: (b, total_tokens) → (b, 1, 1, total_tokens)
#             pad_mask = attention_mask[:, None, None, :] == 0  # True = padding
#             causal_mask = causal_mask.unsqueeze(0).unsqueeze(0) | pad_mask
#         else:
#             causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, q_len, k_len)

#         # ========= Flash Attention（一行搞定） =========
#         context_vec = F.scaled_dot_product_attention(
#             queries, keys, values,
#             attn_mask=causal_mask,
#             dropout_p=self.dropout_rate if self.training else 0.0,
#             is_causal=False,
#         )

#         # (b, num_heads, num_tokens, head_dim) → (b, num_tokens, d_out)
#         context_vec = context_vec.transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)
#         context_vec = self.out_proj(context_vec)
#         return context_vec, new_kv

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

# %% [code] {"execution":{"iopub.status.busy":"2026-11-29T03:46:45.163138Z","iopub.execute_input":"2026-11-29T03:46:45.163660Z","iopub.status.idle":"2026-11-29T03:46:45.184292Z","shell.execute_reply.started":"2026-11-29T03:46:45.163625Z","shell.execute_reply":"2026-11-29T03:46:45.183345Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-29T03:46:45.185573Z","iopub.execute_input":"2026-11-29T03:46:45.186377Z","iopub.status.idle":"2026-11-29T03:46:45.207083Z","shell.execute_reply.started":"2026-11-29T03:46:45.186348Z","shell.execute_reply":"2026-11-29T03:46:45.206499Z"}}
# ############################ Transformer Block ######################
# class TransformerBlock(nn.Module):
#     def __init__(self, cfg):
#         super().__init__()
#         self.att = MultiHeadAttention(
#         d_in = cfg["emb_dim"],
#         d_out = cfg["emb_dim"],
#         context_length = cfg["context_length"],
#         num_heads = cfg["n_heads"],
#         dropout = cfg["drop_rate"],
#         qkv_bias = cfg["qkv_bias"]
#         )
#         self.ff = FeedForward(cfg)
#         self.norm1 = LayerNorm(cfg["emb_dim"])
#         self.norm2 = LayerNorm(cfg["emb_dim"])
#         self.drop_shortcut = nn.Dropout(cfg["drop_rate"])
#     def forward(self, x, attention_mask=None, past_kv=None):
#         shortcut = x
#         x = self.norm1(x)
#         x, new_kv = self.att(x, attention_mask=attention_mask, past_kv=past_kv)
#         x = self.drop_shortcut(x)
#         x = x + shortcut

#         shortcut = x
#         x = self.norm2(x)
#         x = self.ff(x)
#         x = self.drop_shortcut(x)
#         x = x + shortcut
#         return x, new_kv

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


################  模型完整的测试代码 ################################
# ===================== lora_modules.py =====================

class LoRALayer(nn.Module):
    """A: kaiming 初始化；B: 零初始化 → 保证初始输出等价 base"""
    def __init__(self, in_dim, out_dim, rank=8, alpha=16, dropout=0.0):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.A = nn.Parameter(torch.empty(in_dim, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(rank, out_dim))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return (self.drop(x) @ self.A @ self.B) * self.scaling


class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank=8, alpha=16, dropout=0.0):
        super().__init__()
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False
        self.lora = LoRALayer(linear.in_features, linear.out_features,
                            rank, alpha, dropout)
        self.lora_scale = 1.0          # 运行时开关，不进 state_dict

    def forward(self, x):
        if self.lora_scale == 0.0:
            return self.linear(x)
        return self.linear(x) + self.lora_scale * self.lora(x)


def apply_lora_to_model(model, rank=8, alpha=16, dropout=0.0,
                        exclude=("out_head", "lm_head"), verbose=False):
    """
    递归替换 nn.Linear。exclude 中的名字子串命中则跳过（保留原层，仍冻结）。
    ⚠️ 默认排除输出层：大词表上 rank=8 修正会导致概率坍缩（已实验证实）
    """
    for name, module in list(model.named_children()):
        if isinstance(module, nn.Linear):
            if any(s in name for s in exclude):
                if verbose:
                    print(f"  skip  {name}")
                continue
            setattr(model, name, LinearWithLoRA(module, rank, alpha, dropout))
            if verbose:
                print(f"  apply {name}  {module.in_features}->{module.out_features}")
        else:
            apply_lora_to_model(module, rank, alpha, dropout, exclude, verbose)
    return model


def set_lora_scale(model, scale, only=None, exclude=None):
    """运行时调节 LoRA 强度，不修改任何权重"""
    n = 0
    for name, m in model.named_modules():
        if isinstance(m, LinearWithLoRA):
            if only and only not in name:
                continue
            if exclude and exclude in name:
                continue
            m.lora_scale = scale
            n += 1
    print(f"set lora_scale={scale} on {n} layers")


def count_lora_params(model):
    return sum(p.numel() for n, p in model.named_parameters() if ".lora." in n)




# ===================== load_utils.py =====================
import os
import torch


def load_model_with_lora(base_model_path, lora_path, config,
                        rank=8, alpha=16, device=None,
                        exclude=("out_head", "lm_head"),
                        strict_base=True, verbose=True):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------- 1. 骨架 ----------
    model = GPT_MODEL(config)

    # ---------- 2. base 权重（严格检查） ----------
    assert os.path.exists(base_model_path), f"base 不存在: {base_model_path}"
    sd = torch.load(base_model_path, map_location="cpu")
    if isinstance(sd, dict) and "model_state" in sd:      # 兼容打包格式
        sd = sd["model_state"]

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if verbose:
        print(f"[base] missing={len(missing)} unexpected={len(unexpected)}")
        if missing:    print("  missing 示例:", missing[:8])
        if unexpected: print("  unexpected 示例:", unexpected[:8])
    if strict_base:
        assert not missing and not unexpected, (
            f"❌ base 权重不匹配！missing={len(missing)}, unexpected={len(unexpected)}\n"
            f"   说明 config 与 checkpoint 架构不一致，继续运行必然输出乱码。"
        )
    print("✅ base 加载完成")

    # ---------- 3. 挂 LoRA（必须在 load base 之后） ----------
    apply_lora_to_model(model, rank=rank, alpha=alpha, exclude=exclude)
    n_lora = count_lora_params(model)
    print(f"✅ LoRA 挂载完成，可训练参数 {n_lora:,}")

    # ---------- 4. LoRA 权重（键集合必须完全一致） ----------
    if lora_path:
        assert os.path.exists(lora_path), f"LoRA 不存在: {lora_path}"
        lsd = torch.load(lora_path, map_location="cpu")
        if isinstance(lsd, dict) and "lora" in lsd:
            lsd = lsd["lora"]

        real = {k for k, _ in model.named_parameters() if ".lora." in k}
        ckpt = set(lsd.keys())
        only_ckpt, only_model = ckpt - real, real - ckpt
        if only_ckpt or only_model:
            print("❌ LoRA 键不匹配")
            print("  ckpt 独有:", sorted(only_ckpt)[:8])
            print("  模型独有:", sorted(only_model)[:8])
            raise AssertionError(
                "LoRA 与当前模型不配套（rank/exclude/base 架构不同），请勿继续。"
            )

        model.load_state_dict(lsd, strict=False)
        nz = sum(1 for k, v in lsd.items() if k.endswith(".B") and v.norm() > 1e-8)
        tot = sum(1 for k in lsd if k.endswith(".B"))
        print(f"✅ LoRA 加载完成 ({len(lsd)} 张量, B 非零 {nz}/{tot})")
        if nz == 0:
            print("⚠️ 所有 B 均为 0 → LoRA 等价于 base，训练可能未生效")

    model.to(device).eval()
    return model


# ===================== decoding.py =====================
import torch


@torch.no_grad()
def apply_penalties(logits, seen_ids, rep_penalty=1.3, no_repeat_ngram=3):
    """logits: [1, V]，原地修改；seen_ids = prompt + 已生成"""
    if rep_penalty != 1.0 and seen_ids:
        idx = torch.tensor(sorted(set(seen_ids)), device=logits.device, dtype=torch.long)
        v = logits[0, idx]
        logits[0, idx] = torch.where(v > 0, v / rep_penalty, v * rep_penalty)

    n = no_repeat_ngram
    if n and len(seen_ids) >= n:
        pre = tuple(seen_ids[-(n - 1):])
        banned = {seen_ids[i + n - 1]
                for i in range(len(seen_ids) - n + 1)
                if tuple(seen_ids[i:i + n - 1]) == pre}
        if banned:
            bidx = torch.tensor(list(banned), device=logits.device, dtype=torch.long)
            logits[0, bidx] = float("-inf")
    return logits


@torch.no_grad()
def sample_next(logits, temperature=0.8, top_k=40, top_p=0.9, do_sample=True):
    if not do_sample:
        return logits.argmax(-1, keepdim=True)

    lg = logits / max(temperature, 1e-5)
    if top_k:
        v, _ = torch.topk(lg, min(top_k, lg.size(-1)))
        lg = lg.masked_fill(lg < v[:, [-1]], float("-inf"))
    if top_p:
        srt, idx = torch.sort(lg, descending=True)
        p = torch.softmax(srt, -1)
        rm = (torch.cumsum(p, -1) - p) > top_p      # 保留首个越界 token
        srt = srt.masked_fill(rm, float("-inf"))
        lg = torch.empty_like(lg).scatter_(1, idx, srt)
    return torch.multinomial(torch.softmax(lg, -1), 1)


def build_prompt(tokenizer, user, system=None):
    """优先用 chat_template，保证与训练一致"""
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(msgs, tokenize=False,
                                            add_generation_prompt=True)
    # 回退：手写 ChatML（注意 \n）
    s = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    return s + f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


def get_stop_ids(tokenizer):
    ids = {tokenizer.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tokenizer.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0:
            ids.add(i)
    return {i for i in ids if i is not None}


# ===================== generate.py =====================
import torch


@torch.no_grad()
def generate_raw(model, tokenizer, prompt, max_new_tokens=256,
                temperature=0.8, top_k=40, top_p=0.9, ctx_len=1024,
                rep_penalty=1.3, no_repeat_ngram=3, do_sample=True,
                use_cache=True, return_stats=False):
    model.eval()
    device = next(model.parameters()).device

    enc = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    ids = enc["input_ids"].to(device)
    if ids.shape[1] >= ctx_len:
        ids = ids[:, -(ctx_len - 1):]

    prompt_ids = ids[0].tolist()
    stop = get_stop_ids(tokenizer)
    budget = min(max_new_tokens, ctx_len - ids.shape[1])
    if budget <= 0:
        return ("", {}) if return_stats else ""

    gen, full = [], ids
    out = model(ids, use_cache=use_cache)
    logits = out["logits"][:, -1, :].float()
    past = out.get("past_kv") if use_cache else None

    hit_stop = False
    for _ in range(budget):
        lg = apply_penalties(logits.clone(), prompt_ids + gen,
                            rep_penalty, no_repeat_ngram)
        nxt = sample_next(lg, temperature, top_k, top_p, do_sample)
        tid = nxt.item()
        if tid in stop:
            hit_stop = True
            break
        gen.append(tid)

        if use_cache:
            out = model(nxt, past_kv=past, use_cache=True)
            past = out["past_kv"]
        else:
            full = torch.cat([full, nxt], dim=1)
            out = model(full[:, -ctx_len:], use_cache=False)
        logits = out["logits"][:, -1, :].float()

    text = tokenizer.decode(gen, skip_special_tokens=True)
    if return_stats:
        return text, {"n_tokens": len(gen), "hit_stop": hit_stop,
                    "prompt_len": len(prompt_ids)}
    return text


@torch.no_grad()
def chat(model, tokenizer, user, system=None, **kw):
    return generate_raw(model, tokenizer, build_prompt(tokenizer, user, system), **kw)


# ===================== diagnostics.py =====================
import json
import torch


@torch.no_grad()
def check_kv_equivalence(model, tokenizer, text="话说唐僧师徒四人西行取经",
                        device=None, verbose=True):
    """KV cache 正确性：prefill(n-1)+decode(1) 必须等价于一次前向 n"""
    device = device or next(model.parameters()).device
    ids = tokenizer(text, add_special_tokens=False,
                    return_tensors="pt").input_ids.to(device)
    assert ids.shape[1] >= 2

    full = model(ids, use_cache=False)["logits"][:, -1, :].float()
    out = model(ids[:, :-1], use_cache=True)
    step = model(ids[:, -1:], past_kv=out["past_kv"],
                use_cache=True)["logits"][:, -1, :].float()

    diff = (full - step).abs().max().item()
    same = full.argmax().item() == step.argmax().item()
    if verbose:
        print(f"[KV] max logits diff = {diff:.6f} | argmax 一致 = {same}")
        print("  ✅ KV 正确" if diff < 1e-2 and same else "  ❌ KV 有 bug（位置偏移/mask）")
    return diff, same


@torch.no_grad()
def check_generation_consistency(model, tokenizer, prompt, n=60):
    """贪心解码下 KV 与无 KV 必须逐 token 相同"""
    torch.manual_seed(0)
    a = generate_raw(model, tokenizer, prompt, do_sample=False,
                    use_cache=True, max_new_tokens=n,
                    rep_penalty=1.0, no_repeat_ngram=0)
    torch.manual_seed(0)
    b = generate_raw(model, tokenizer, prompt, do_sample=False,
                    use_cache=False, max_new_tokens=n,
                    rep_penalty=1.0, no_repeat_ngram=0)
    print("[gen一致性]", a == b)
    print("  KV  :", a[:120])
    print("  NoKV:", b[:120])
    return a == b


@torch.no_grad()
def check_corpus_loss(model, tokenizer, txt_path, n_chars=2000, device=None):
    """base 在预训练语料上的 loss：<3 记住了 / 5~7 欠训练 / >9 词表错位"""
    device = device or next(model.parameters()).device
    txt = open(txt_path, encoding="utf-8").read()[:n_chars]
    ids = tokenizer(txt, add_special_tokens=False,
                    return_tensors="pt").input_ids.to(device)
    out = model(ids, attention_mask=torch.ones_like(ids), labels=ids)
    loss = out["loss"].item()
    print(f"[语料 loss] {loss:.4f}  (ppl={torch.exp(torch.tensor(loss)):.1f})")
    return loss


def check_vocab_consistency(config, tokenizer, base_weight_path):
    sd = torch.load(base_weight_path, map_location="cpu")
    if "model_state" in sd:
        sd = sd["model_state"]
    shapes = {k: tuple(v.shape) for k, v in sd.items()
                if any(s in k for s in ("tok_emb", "wte", "embed", "out_head", "lm_head"))}
    print("[词表一致性]")
    for k, v in shapes.items():
        print(f"  ckpt {k}: {v}")
    print(f"  config vocab_size = {config.get('vocab_size')}")
    print(f"  len(tokenizer)    = {len(tokenizer)}")
    return shapes


@torch.no_grad()
def scan_lora_scale(model, tokenizer, prompt, scales=(0.0, 0.25, 0.5, 0.75, 1.0),
                    n=100, **kw):
    """扫描 LoRA 强度，定位过拟合/幅度过大"""
    for s in scales:
        set_lora_scale(model, s)
        out = generate_raw(model, tokenizer, prompt, do_sample=False,
                           max_new_tokens=n, **kw)
        print(f"\n===== scale={s} =====\n{out}")
    set_lora_scale(model, 1.0)


@torch.no_grad()
def check_sft_recall(model, tokenizer, json_path, idx=0, **kw):
    """用训练集原问题测试，判断 SFT 是否真的学到"""
    item = json.load(open(json_path, encoding="utf-8"))[idx]
    p = build_prompt(tokenizer, item["instruction"],
                    item.get("system", "你是一个历史专家"))
    print("[prompt]", repr(p))
    print("[模型]", generate_raw(model, tokenizer, p, do_sample=False, **kw))
    print("[答案]", item["output"])


# ===================== main.py =====================
import torch
from datetime import datetime

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE = "CNLiteral4PLr3e4.pth"
LORA = "lora_sft_weights10epon.pth"
CORPUS = "pretrain_body_clean.txt"
SFT = "sft_data.json"

SYSTEM = "你熟读红楼梦,西游记,水浒传,三国演义,聊斋志异等古书，回答贴合原著，语言偏古风简洁。"

GEN_KW = dict(max_new_tokens=256, temperature=0.8, top_k=40, top_p=0.9,
            rep_penalty=1.3, no_repeat_ngram=3, do_sample=True, ctx_len=1024)


def run_diagnostics(model, tokenizer):
    print("\n" + "=" * 60 + "\n诊断\n" + "=" * 60)
    check_vocab_consistency(NEW_CONFIG, tokenizer, BASE)
    check_kv_equivalence(model, tokenizer, device=DEVICE)
    p = build_prompt(tokenizer, "孙悟空的师父是谁？", SYSTEM)
    check_generation_consistency(model, tokenizer, p)
    try:
        check_corpus_loss(model, tokenizer, CORPUS, device=DEVICE)
    except Exception as e:
        print("语料 loss 跳过:", e)
    print("\n--- LoRA scale 扫描 ---")
    scan_lora_scale(model, tokenizer, p, scales=(0.0, 0.5, 1.0), n=80)
    print("\n--- 训练集召回 ---")
    try:
        check_sft_recall(model, tokenizer, SFT)
    except Exception as e:
        print("SFT 召回跳过:", e)


def main(diag=True):
    model = load_model_with_lora(
        base_model_path=BASE, lora_path=LORA, config=NEW_CONFIG,
        rank=8, alpha=16, device=DEVICE,
        exclude=("out_head", "lm_head"),
        strict_base=True,          # ⚠️ 不匹配立即报错，不要静默
    )
    if diag:
        run_diagnostics(model, tokenizer)

    print("\n" + "=" * 60)
    print("对话开始（exit 退出；/diag 重新诊断；/scale 0.5 调强度）")
    print("=" * 60)
    while True:
        try:
            q = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q == "exit":
            break
        if q == "/diag":
            run_diagnostics(model, tokenizer); continue
        if q.startswith("/scale"):
            try:
                set_lora_scale(model, float(q.split()[1]))
            except Exception:
                print("用法: /scale 0.5")
            continue

        t0 = datetime.now()
        res, st = generate_raw(model, tokenizer,
                            build_prompt(tokenizer, q, SYSTEM),
                            return_stats=True, **GEN_KW) # pyright: ignore[reportArgumentType]
        dt = (datetime.now() - t0).total_seconds()
        print(f"模型：{res}")
        n = max(st["n_tokens"], 1) # type: ignore
        print(f"[{dt:.2f}s | {st['n_tokens']} tok | {n/dt:.1f} tok/s | " # type: ignore
            f"stop={st['hit_stop']}]") # type: ignore


if __name__ == "__main__":
    main(diag=True)
