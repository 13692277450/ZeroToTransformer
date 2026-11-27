# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-27T02:09:14.637412Z","iopub.execute_input":"2026-11-27T02:09:14.637909Z","iopub.status.idle":"2026-11-27T02:09:17.453669Z","shell.execute_reply.started":"2026-11-27T02:09:14.637867Z","shell.execute_reply":"2026-11-27T02:09:17.452603Z"}}
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import random

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
# for dirname, _, filenames in os.walk('/kaggle/input'):
#     for filename in filenames:
#         print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

# kagglehub.dataset_download('<owner>/<dataset-slug>')
import torch, gc

gc.collect()
torch.cuda.empty_cache() # 👈 强制清空显存碎片
#=========================================================
os.environ['TF_FORCE_GPU_ALLOW_GROWTH']='true'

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
# os.environ["CUDA_VISIBLE_DEVICES"] = "1" 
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

import torch
import numpy._core.multiarray
from torch.serialization import add_safe_globals

# 放在 torch.load 之前
add_safe_globals([numpy._core.multiarray._reconstruct])

# from mainScore import format_input, check_if_running, generate_model_scores, query_model, console
from rich.console import Console
console = Console()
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

qwen_vocab_size = len(tokenizer)# 通常是 151,646 或 151,936 左右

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


# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-27T02:09:17.455428Z","iopub.execute_input":"2026-11-27T02:09:17.455905Z","iopub.status.idle":"2026-11-27T02:09:17.463967Z","shell.execute_reply.started":"2026-11-27T02:09:17.455874Z","shell.execute_reply":"2026-11-27T02:09:17.463104Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-27T02:09:17.465219Z","iopub.execute_input":"2026-11-27T02:09:17.465700Z","iopub.status.idle":"2026-11-27T02:09:17.486915Z","shell.execute_reply.started":"2026-11-27T02:09:17.465660Z","shell.execute_reply":"2026-11-27T02:09:17.485887Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-27T02:09:17.489380Z","iopub.execute_input":"2026-11-27T02:09:17.489718Z","iopub.status.idle":"2026-11-27T02:09:17.519150Z","shell.execute_reply.started":"2026-11-27T02:09:17.489688Z","shell.execute_reply":"2026-11-27T02:09:17.518120Z"}}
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

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-27T02:09:17.522076Z","iopub.execute_input":"2026-11-27T02:09:17.522409Z","iopub.status.idle":"2026-11-27T02:09:17.542825Z","shell.execute_reply.started":"2026-11-27T02:09:17.522382Z","shell.execute_reply":"2026-11-27T02:09:17.541764Z"}}
############################ MultiHeadAttention ######################
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, num_heads, dropout, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
            "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length),
                    diagonal=1)
        )
    def forward(self, x, attention_mask=None):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        values = self.W_value(x)
        queries = self.W_query(x)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(
            b, num_tokens, self.num_heads, self.head_dim
        )
        keys = keys.transpose(1,2)
        queries = queries.transpose(1,2)
        values = values.transpose(1,2)
        
        attn_scores = queries @ keys.transpose(2,3)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens] # type: ignore
        
        attn_scores.masked_fill_(mask_bool, -torch.inf)
        if attention_mask is not None:
            extended_mask = attention_mask[:,None, None,:]
            attn_scores = attn_scores.masked_fill(extended_mask == 0, -torch.inf)
        
        attn_weights = torch.softmax(
            attn_scores /keys.shape[-1]**0.5, dim=-1
        )
        context_vec = (attn_weights @ values).transpose(1,2)
        context_vec = context_vec.contiguous().view(
            b, num_tokens, self.d_out
        )
        context_vec = self.out_proj(context_vec)
        return context_vec        
        
############################ CausalAttention ######################

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-27T02:09:17.544512Z","iopub.execute_input":"2026-11-27T02:09:17.544812Z","iopub.status.idle":"2026-11-27T02:09:17.572274Z","shell.execute_reply.started":"2026-11-27T02:09:17.544776Z","shell.execute_reply":"2026-11-27T02:09:17.570864Z"}}
############################ Transformer Block ######################
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
        d_in = cfg["emb_dim"],
        d_out = cfg["emb_dim"],
        context_length = cfg["context_length"],
        num_heads = cfg["n_heads"],
        dropout = cfg["drop_rate"],
        qkv_bias = cfg["qkv_bias"]
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])
    def forward(self, x, attention_mask=None):
        # 第一个子层：多头因果注意力
        shortcut = x            # 1. 备份原始输入
        x = self.norm1(x)       # 2. 层归一化（稳定数值）
        x = self.att(x, attention_mask)         # 3. 多头因果注意力（提取上下文关系）
        x = self.drop_shortcut(x) # 4. Dropout（训练时防止过拟合，推理时关闭）
        x = x + shortcut        # 5. 第一次残差连接（将处理后的特征与原始输入相加）
        
        # 第二个子层：前馈神经网络
        shortcut = x             # 🚨 注意：这里拼写错了！应该是 shortcut
        x = self.norm2(x)       # 6. 再次层归一化
        x = self.ff(x)          # 7. 前馈网络（先膨胀到 4 倍，GELU 激活，再收缩回原维度）
        x = self.drop_shortcut(x) # 8. Dropout
        x = x + shortcut        # 9. 第二次残差连接
        return x

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-27T02:09:17.573836Z","iopub.execute_input":"2026-11-27T02:09:17.574495Z","iopub.status.idle":"2026-11-27T02:09:17.603926Z","shell.execute_reply.started":"2026-11-27T02:09:17.574454Z","shell.execute_reply":"2026-11-27T02:09:17.602774Z"}}
############################ GPT MODEL ##########################
class GPT_MODEL(torch.nn.Module):
    
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
            
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )
    def forward(self, input_ids, attention_mask=None, labels=None):
        batch_size, seq_len = input_ids.shape
    
        tok_embeds = self.tok_emb(input_ids)
        pos_embeds = self.pos_emb(
            torch.arange(seq_len, device=input_ids.device)
        )
    
        x = self.drop_emb(tok_embeds + pos_embeds)
    
        for block in self.trf_blocks:
            x = block(x, attention_mask)
    
        x = self.final_norm(x)
        logits = self.out_head(x)
    
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
    
            valid_targets = shift_labels != -100
            if not valid_targets.any():
                raise ValueError(
                    "labels 全部为 -100；请检查 token ID 和 collate_fn"
                )
    
            loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
    
        return {"logits": logits, "loss": loss}


############ MODEL ############################

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-27T02:09:17.605440Z","iopub.execute_input":"2026-11-27T02:09:17.606059Z","iopub.status.idle":"2026-11-27T02:09:19.793678Z","shell.execute_reply.started":"2026-11-27T02:09:17.606004Z","shell.execute_reply":"2026-11-27T02:09:19.792429Z"}}

model = GPT_MODEL(NEW_CONFIG)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model.eval()
model.to(device)

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-27T02:09:19.795088Z","iopub.execute_input":"2026-11-27T02:09:19.795494Z","iopub.status.idle":"2026-11-27T02:09:19.808183Z","shell.execute_reply.started":"2026-11-27T02:09:19.795455Z","shell.execute_reply":"2026-11-27T02:09:19.807012Z"}}
############################Prepare Data############################

def collate_fn0(batch):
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
    tokenizer.truncation_size="right"
    tokenizer.padding_size="right"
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
def collate_fn(batch):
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


# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"iopub.status.busy":"2026-11-27T02:09:19.812526Z","iopub.execute_input":"2026-11-27T02:09:19.812981Z","iopub.status.idle":"2026-11-27T02:09:38.249656Z","shell.execute_reply.started":"2026-11-27T02:09:19.812920Z","shell.execute_reply":"2026-11-27T02:09:38.248531Z"}}
import torch
from torch.utils.data import Dataset, DataLoader


################ CN Literal Dataset #######################

class SingleFileTextDataset(Dataset):
    def __init__(self, file_path, chunk_size=1000):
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

################ Baike Dataset Kimi #######################

# class QABaseDatasetChatML(Dataset):
#     def __init__(self, jsonl_path, tokenizer, max_len=512,
#                  system="你是一个乐于助人的中文助手，回答简洁准确。"):
#         self.tokenizer = tokenizer
#         self.max_len = max_len
#         self.system = system
#         self.samples = []

#         with open(jsonl_path, "r", encoding="utf-8") as f:
#             for line in f:
#                 line = line.strip()
#                 if not line:
#                     continue
#                 try:
#                     d = json.loads(line)
#                 except json.JSONDecodeError:
#                     continue

#                 title = (d.get("title") or "").strip().rstrip("?？ ")
#                 desc  = (d.get("desc") or "").strip()
#                 ans   = (d.get("answer") or "").strip()

#                 if len(ans) < 10 or len(title) < 4:
#                     continue
#                 if "http" in ans or "www." in ans:
#                     continue

#                 question = title if not desc else f"{title}\n{desc}"

#                 messages = [
#                     {"role": "system", "content": self.system},
#                     {"role": "user",   "content": question},
#                     {"role": "assistant", "content": ans},
#                 ]
#                 # 👇 套 ChatML 模板，格式 token 也进入训练
#                 text = tokenizer.apply_chat_template(
#                     messages, tokenize=False, add_generation_prompt=False)
#                 self.samples.append(text)

#         print(f"✅ 加载 {len(self.samples)} 条 ChatML QA 样本")

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):
#         ids = self.tokenizer.encode(self.samples[idx])[: self.max_len]
#         return ids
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
# full_dataset = SingleFileTextDataset("/kaggle/input/datasets/mangzhang/dataset/pretrain_body_clean.txt")
full_dataset = PretrainDataset("D:/Project/AI/ZeroToTransformer/baike/baike_qa_train.json", tokenizer) 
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


############################ Only keep 5 checkpoints ################################################
CKPT_DIR = "ckpt"
ckpt_root = CKPT_DIR
def keep_last_n_ckpt(ckpt_root, keep_num=5):
    if not os.path.exists(ckpt_root):
        return
    gstep_list = []
    for name in os.listdir(ckpt_root):
        full_path = os.path.join(ckpt_root, name)
        if os.path.isdir(full_path) and name.startswith("gstep_"):
            try:
                num = int(name.split("_")[1])
                gstep_list.append((num, full_path))
            except:
                continue
    if len(gstep_list) <= keep_num:
        return
    gstep_list.sort(key=lambda x:x[0])
    # 前面旧的删掉
    import shutil
    for _, p in gstep_list[:-keep_num]:
        shutil.rmtree(p)
        print(f"🗑️ 删除旧断点: {p}")

########################## Get latest checkpoint path ###############################################

def get_latest_ckpt_path(ckpt_root):
    """找到 gstep_xxx 里面编号最大的文件夹，返回完整路径；无断点返回None"""
    if not os.path.exists(ckpt_root):
        return None

    gstep_list = []
    for name in os.listdir(ckpt_root):
        full_path = os.path.join(ckpt_root, name)
        if not os.path.isdir(full_path):
            continue
        # 匹配 gstep_数字
        if name.startswith("gstep_"):
            try:
                num = int(name.split("_")[1])
                gstep_list.append((num, full_path))
            except ValueError:
                continue

    if not gstep_list:
        return None
    # 按gstep数字排序，取最大
    gstep_list.sort(key=lambda x: x[0])
    latest_gstep, latest_path = gstep_list[-1]
    print(f"最新断点: {latest_path} (gstep={latest_gstep})")
    return latest_path, latest_gstep

#############################################################################


# %% [code]
#Qwen 单卡保存断点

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
    epochs = 4
    accum = 16

    train_dataloader = DataLoader(
       train_dataset,
       batch_size=2,
       shuffle=True,
       collate_fn=collate_fn,
    )

    # total_steps：【参数更新总步数】= 总batch / 累积数 * epoch
    total_update_steps  = math.ceil(len(train_dataloader) / accum) * epochs
    warmup_steps = max(1, min(200, total_update_steps // 10))
    cosine_steps = max(1, total_update_steps - warmup_steps)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1 )
    warmup_sched = LinearLR(optimizer, start_factor=0.001, end_factor=1.0, total_iters=warmup_steps)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=cosine_steps, eta_min=3e-5)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_sched, cosine_sched],
        milestones=[warmup_steps]
    )

    # ========== 断点恢复：拿到gstep（全局更新步数）、start_epoch、step_in_epoch、best_val ==========
    gstep, start_epoch, step_in_epoch, best_val_loss = restore_trainer(resume_dir, optimizer, scheduler, device)
    model.train()
    start_time = datetime.now()
    print("Training start....\n")

    for epoch in range(start_epoch, epochs):
        step_in_epoch = 0
        # if IS_DDP:
        #     train_sampler.set_epoch(epoch)

        for batch_idx, batch in enumerate(train_dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs["loss"]
            loss = loss / accum
            loss.backward()
            print(f"batch_idx: {batch_idx}")

            update_flag = False
            if (batch_idx + 1) % accum == 0:
                update_flag = True
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                gstep += 1
                print(f"^^^^^^^^^^^ Lr: {optimizer.param_groups[0]['lr']:.2e} ^^^^^^^^^^^^^^^^")
                print(f"%%%%%%%%%%%%%%%% Loss: {loss.item()*accum:.4f} %%%%%%%%%%%%%%%%")
                # 更新触发时才打印lr、gstep、保存
                if gstep % 2 == 0:
                    print(f"Time now is ---- , {datetime.now()} , Train Loss: {loss.item()*accum:.4f}")
                    print(f"*********** Loss={loss.item()*accum:.4f}  lr={optimizer.param_groups[0]['lr']:.2e}  **************"
                        f"*********** 有效label数={(labels != -100).sum().item()} ****************")
                    print(f"========== 第 gstep:{gstep} 轮训练完成！ TimeSpend {datetime.now() - start_time}==========")

                if gstep % 2 == 0:
                    ckpt_path = os.path.join(CKPT_DIR, f"gstep_{gstep}")
                    save_ckpt(model, optimizer, scheduler, gstep, epoch, step_in_epoch,
                            path=ckpt_path,
                            extra=None, with_optim=True, IS_DDP=False
                        )
                    print(f"✅ 保存checkpoint模型到 {ckpt_path}")

            # 普通batch调试打印：只打印loss，**不要打印lr！**
            print(f"[debug] batch_idx:{batch_idx}, batch_loss:{loss.item()*accum:.4f}, update={update_flag}")

            step_in_epoch += 1

        # epoch结束，清空残余梯度（重点！解决末尾不足accum的梯度残留）
        optimizer.zero_grad()
        print(f"****&&&&&&&&&&&&& 第 epoch: {epoch} 轮训练彻底完成！ TimeSpend {datetime.now() - start_time} &&&&&&&&&&&&&&&&&****")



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

# 



############################评估模式############################


############################SAVE MODEL############################
import re
def save_model():
    
 # 1. 获取当前时间戳（比如 20261113_153022）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    file_name = f"baikenews.pth"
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
    print("*********** Checkpoint save as: model_checkpoint.pth **************")

##########################MAIN############################

# 按装订区域中的绿色按钮以运行脚本。
if __name__ == '__main__':
    # logger.info("Starting the prepare data...")
    # prepare_data()
    logger.info("Starting the train data...")
    console.print("Training data...", style='blue')
    # 启动前自动查找最新断点
    base_path = CKPT_DIR 

    resume_info = get_latest_ckpt_path(CKPT_DIR)
    if resume_info:
        resume_dir, latest_gstep = resume_info
        print(f"✅ 自动找到最新断点目录：{resume_dir} , gstep={latest_gstep}")
    else:
        resume_dir = None
        print("⚠️ 无断点，全新训练")

    # 传给 build_model：resume_dir 直接是 gstep_N 文件夹
    model = build_model(base_weight_path=None, resume_dir=resume_dir) # 检查续训练是否成立
    model = model.to(device)

    train_dataTxt(
        model=model,
        device=device,
        train_dataset=train_dataset,
        resume_dir=resume_dir, # pyright: ignore[reportArgumentType]
        local_rank=0
    )
    # pyright: ignore[reportArgumentType]

    logger.info("Starting the save model...")
    save_model()
    


# model=GPT_MODEL(NEW_CONFIG)
# model.to(device)
# model.load_state_dict(torch.load("/kaggle/working/CNLiteral4PLr3e4.pth", map_location=torch.device('cpu')))
# model.eval()

# Doubao 测试对话

import torch

import torch

def generate_raw(model, tokenizer, prompt, max_new_tokens=512, temperature=0.7):
    model.eval()
    device = next(model.parameters()).device
    input_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    max_ctx_len = NEW_CONFIG["context_length"]

    with torch.no_grad():
        for _ in range(max_new_tokens):
            input_ids = input_ids[:, -max_ctx_len:]
            out = model(input_ids)
            logits = out["logits"]
            logits = logits[:, -1, :]

            if temperature > 0:
                logits = logits / temperature
                probs = torch.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            else:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)

            if next_id.item() == tokenizer.eos_token_id:
                break
            input_ids = torch.cat([input_ids, next_id], dim=-1)

    full_text = tokenizer.decode(input_ids[0], skip_special_tokens=False)
    seg = "<|im_start|>assistant\n"
    if seg in full_text:
        answer = full_text.split(seg)[-1].replace("<|im_end|>", "")
    else:
        answer = full_text
    return answer


# # 使用示例
# model = GPT_MODEL(NEW_CONFIG).to(device)
# # 加载原始基座权重，不要load lora
# raw_weight = torch.load("CNLiteral4PLr3e4.pth", map_location=device)
# model.load_state_dict(raw_weight)

# if __name__ == "__main__":
#     print("===== 手搓模型 - 原生基线 =====")
#     while True:
#         q = input("你：")
#         if q == "exit":
#             break
#         prompt = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
#         print("模型：", generate_raw(model, tokenizer, prompt))



def generate_text0(model, prompt, max_new_tokens=150):
    model.eval()
    # 用你训练时用的 Qwen 分词器编码
    input_ids = tokenizer.encode(prompt)
    input_tensor = torch.tensor([input_ids]).to(device)

     # Qwen 通常有两个结束符，一个是句子结束，一个是对话轮次结束
    eos_token_id = tokenizer.eos_token_id
    # 如果你的 tokenizer 有 im_end 这个特殊 token，把它也加进来
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tokenizer.get_vocab() else None
    stop_ids = [eos_token_id]
    if im_end_id is not None:
        stop_ids.append(im_end_id)
    for _ in range(max_new_tokens):
        with torch.no_grad():
            idx_cond = input_tensor[:, -1024:]
            outputs = model(input_ids=idx_cond)
            logits = outputs["logits"][:, -1, :] / 0.7  # 👈 温度降到 0.1，极其保守！

            # 不要随机抽样，直接拿概率最大的那个词（贪心搜索）
            next_token = torch.argmax(logits, dim=-1).unsqueeze(0)

            input_tensor = torch.cat([input_tensor, next_token], dim=-1)

            # 遇到 <|im_end|> 或 <|endoftext|> 就停
              # ✅ 动态判断是否撞到了停止符
            if next_token.item() in stop_ids:
                break

    return tokenizer.decode(input_tensor[0].tolist())

# 用你训练数据中的标准 Prompt 格式（必须带 Qwen 的特殊标记）
# prompt = "<|im_start|>user\n话说唐僧<|im_end|>\n<|im_start|>assistant\n"
# print(generate_text0(model, prompt))

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"execution_failed":"2026-11-27T02:28:46.010Z"}}
@torch.no_grad()
def generate_text33(model, prompt, max_new_tokens=150,
                temperature=0.8, top_k=40, top_p=0.9,
                repetition_penalty=1.3, no_repeat_ngram=3,
                do_sample=True):
    model.eval()
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    plen = x.shape[1]

    eos = tokenizer.eos_token_id
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop = {i for i in [eos, im_end] if i is not None}
    max_ctx = NEW_CONFIG.get("context_length", 1024)

    for _ in range(max_new_tokens):
        inp = x if x.shape[1] <= max_ctx else torch.cat(
            [x[:, :plen], x[:, -(max_ctx - plen):]], dim=1)
        logits = model(input_ids=inp,
                    attention_mask=torch.ones_like(inp))["logits"][:, -1, :].float()

        # ✅ 重复惩罚：对已出现过的 token 降权
        if repetition_penalty != 1.0:
            for t in set(x[0].tolist()):
                logits[0, t] = logits[0, t] / repetition_penalty if logits[0, t] > 0 \
                               else logits[0, t] * repetition_penalty

        # ✅ 禁止重复 n-gram，直接掐断循环
        if no_repeat_ngram and x.shape[1] >= no_repeat_ngram:
            seq = x[0].tolist()
            prefix = tuple(seq[-(no_repeat_ngram - 1):])
            banned = {seq[i + no_repeat_ngram - 1]
                    for i in range(len(seq) - no_repeat_ngram + 1)
                    if tuple(seq[i:i + no_repeat_ngram - 1]) == prefix}
            for t in banned:
                logits[0, t] = float("-inf")

        if do_sample:
            logits = logits / temperature
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
            srt, idx = torch.sort(logits, descending=True)
            p = torch.softmax(srt, -1)
            rm = (torch.cumsum(p, -1) - p) > top_p
            srt = srt.masked_fill(rm, float("-inf"))
            logits = torch.empty_like(logits).scatter_(1, idx, srt)
            nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        else:
            nxt = logits.argmax(-1, keepdim=True)

        x = torch.cat([x, nxt], dim=1)
        if nxt.item() in stop:
            break

    return tokenizer.decode(x[0, plen:].tolist(), skip_special_tokens=True)


# # 使用示例
# model = GPT_MODEL(NEW_CONFIG).to(device)
# # 加载原始基座权重，不要load lora
# raw_weight = torch.load("CNLiteral4PLr3e4.pth", map_location=device)
# model.load_state_dict(raw_weight)

# if __name__ == "__main__":
#     print("===== 手搓模型 - 原生基线 =====")
#     while True:
#         q = input("你：")
#         if q == "exit":
#             break
#         prompt = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
#         print("模型33：", generate_text33(model, prompt))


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

def apply_lora_to_model(model, rank=8, alpha=16, exclude=("out_head",)): ### Lora训练的时候一定要排除out_head
    for name, module in model.named_children():
        if isinstance(module, nn.Linear) and name not in exclude:
            setattr(model, name, LinearWithLoRA(module, rank, alpha))
        elif isinstance(module, (nn.ModuleList, nn.Sequential, nn.Module)):
            apply_lora_to_model(module, rank, alpha, exclude)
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

def collate_fn_sft(batch):
    max_len = max(len(ids) for ids in batch)
    max_len = min(max_len, 512)  # 微调序列缩短到 512 防显存爆炸
    pad_id = tokenizer.pad_token_id # qwen should be 151643
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")    
    padded_ids, masks, labels = [], [], []
    
    for ids in batch:
        ids = ids[:max_len]
        seq_len = len(ids)
        pad_len = max_len - seq_len
        
        padded = ids.tolist() + [pad_id] * pad_len
        mask = [1] * seq_len + [0] * pad_len
        
        label = [-100] * max_len
        
        # bot_idx = (ids == bot_token_id).nonzero()
        last_im_start = -1
        for i, token_id in enumerate(ids):
            if token_id == im_start_id:
                last_im_start = i
        if last_im_start != -1:
            for i in range(last_im_start, seq_len):
                label[i] = ids[i].item()
                
        padded_ids.append(padded)
        masks.append(mask)
        labels.append(label)
        # labels = torch.cat([labels[:, 1:],
        #             torch.full((labels.size(0), 1), -100, dtype=torch.long)], dim=1)
        
    return {
        "input_ids": torch.tensor(padded_ids, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long)
    }

# ===================== 4. 训练主函数 =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_lora(json_path, base_weight_path, tokenizer):
    # 1. 加载基础模型（你的 GPT_MODEL）
    model = GPT_MODEL(NEW_CONFIG)
    # 加载预训练的 50260 词表权重
    model.load_state_dict(torch.load(base_weight_path, map_location="cpu"))
    print("✅ 基础模型加载完成")

    # 2. 全量挂载 LoRA（把每一层的 Linear 都套上外挂）
    apply_lora_to_model(model, rank=8)
    model.to(device)
    model.train()

    # 3. 检查可训练参数
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ LoRA 挂载完成，可训练参数量: {trainable_params:,}")

    # 4. 准备数据和优化器
    dataset = SFTDataset(json_path, tokenizer)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    
    # 极其重要：学习率必须降到 1e-5
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=1000, eta_min=3e-5)
    num_epochs = 10
    for epoch in range(num_epochs):
        total_loss = 0
        for step, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
          
            # 防呆检查：如果全是 -100，跳过
            # if (labels != -100).sum().item() == 0:
            #     continue

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs["loss"]

            # 强行拦截 NaN
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"⚠️ Step {step} Loss 变 NaN，已拦截！")
                # optimizer.zero_grad()
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            if step % 50 == 0:
                print(f"Epoch {epoch+1}, Step {step}, Loss: {loss.item():.4f}")
                
        print(f"========== Epoch {epoch+1} 完成，平均 Loss: {total_loss / len(dataloader):.4f} ==========")

    # 6. 保存 LoRA 权重
    lora_state = {k: v for k, v in model.state_dict().items() if "lora" in k}
    torch.save(lora_state, "lora_sft_weights10epon.pth")
    torch.save({
        "model_state": model.state_dict(),
        "config": GPT_CONFIG_124M,          # 必须存！否则重建不出结构
    }, "lora_sft_checkpoint.pt")
    print("*********** Checkpoint save as::: model_checkpoint.pth **************")

    print("🎉 LoRA 微调完成，已保存 lora_sft_weights10epon.pth")

# %% [code] {"execution":{"execution_failed":"2026-11-27T02:28:46.010Z"}}
# import os, glob
# print("CWD:", os.getcwd())
# for d in ["/kaggle/working", "/kaggle/input"]:
#     print(f"\n=== {d} ===")
#     for root, dirs, files in os.walk(d):
#         for f in files:
#             p = os.path.join(root, f)
#             print(f"{os.path.getsize(p)/1e6:8.2f} MB  {p}")
# print("\n所有 .pth:", glob.glob("/kaggle/**/*.pth", recursive=True))


# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"execution_failed":"2026-11-27T02:28:46.011Z"}}
json_path = "/kaggle/input/datasets/mangzhang/sft-data-json/sft_new_data.json"
# base_weight_path = "allChineseLiteralCN.pth"
base_weight_path = "/kaggle/working/CNLiteral4PLr3e4.pth"
# train_lora(json_path,base_weight_path,tokenizer)

# %% [code] {"execution":{"execution_failed":"2026-11-27T02:28:46.011Z"}}
# import torch
# sd = torch.load("/kaggle/working/lora_sft_weights10epon.pth", map_location="cpu")
# for k, v in list(sd.items())[:6]:
#     print(k, v.shape, "norm=", v.norm().item())


# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"execution_failed":"2026-11-27T02:28:46.013Z"}}

# import torch

# def load_model_with_lora(base_model_path, lora_path, config):
#     # 1. 先初始化原版模型骨架
#     model = GPT_MODEL(NEW_CONFIG)
    
#     # 2. 加载基础大模型权重（西游记预训练权重）
#     model.load_state_dict(torch.load(base_model_path, map_location="cpu"))
#     print("✅ 基础模型加载完成")
    
#     # 3. 重新把模型里的层替换成带 LoRA 的层（必须和训练时结构一样）
#     model = apply_lora_to_model(model, rank=8)
    
#     # 4. 把微调好的 LoRA 权重“挂载”上去
#     lora_weights = torch.load(lora_path, map_location="cpu")
#     model.load_state_dict(lora_weights, strict=False) # strict=False 允许忽略基础权重
#     print("✅ LoRA 微调权重挂载完成")
    
#     # 5. 移到设备并开启测试模式
#     model.to(device)
#     model.eval()
#     return model
# # # 使用：
# # config = GPT_CONFIG_124M
# model = load_model_with_lora("/kaggle/working/CNLiteral4PLr3e4.pth", "/kaggle/working/lora_sft_weights10epon.pth", NEW_CONFIG)

# #######################################################################################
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

# # 测试

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"execution_failed":"2026-11-27T02:28:46.013Z"}}
# prompt = "薛宝钗的性格特点？"
# print(generate_text(model, prompt))

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"execution_failed":"2026-11-27T02:28:46.013Z"}}
# import json
# import torch

# #######################################################################################
# # 构造 messages
# #######################################################################################
# # 直接定义 s，一条样本
# s = {
#     "system": "你是熟读三国演义的助理，回答简洁准确",
#     "instruction": "刘备是谁？",
#     "output": "刘备，字玄德，蜀汉开国皇帝。"
# }
# #
# if isinstance(s, str):
#     s = json.loads(s)
# if isinstance(s, list):
#     s = s[0]

# messages = [
#     {"role": "system", "content": s["system"]},
#     {"role": "user",   "content": s["instruction"]},
#     {"role": "assistant", "content": s["output"]},
# ]

# #######################################################################################

# def load_model_with_lora(base_model_path, lora_path, config):
#     # 1. 先初始化原版模型骨架
#     model = GPT_MODEL(NEW_CONFIG)

#     # 2. 加载基础大模型权重（西游记预训练权重）
#     model.load_state_dict(torch.load(base_model_path, map_location="cpu"))
#     print("✅ 基础模型加载完成")

#     # 3. 重新把模型里的层替换成带 LoRA 的层（必须和训练时结构一样）
#     model = apply_lora_to_model(model, rank=8)

#     # 4. 把微调好的 LoRA 权重"挂载"上去
#     lora_weights = torch.load(lora_path, map_location="cpu")
#     model.load_state_dict(lora_weights, strict=False)
#     print("✅ LoRA 微调权重挂载完成")

#     # 5. 移到设备并开启测试模式
#     model.to(device)
#     # model.eval()   # ← 你原来有这行
#     return model

# model = load_model_with_lora("/kaggle/working/CNLiteral4PLr3e4.pth", "/kaggle/working/lora_sft_weights10epon.pth", NEW_CONFIG)

# #######################################################################################

# @torch.no_grad()
# def generate_text(model, prompt, max_new_tokens=150,
#                   temperature=0.8, top_k=40, top_p=0.9,
#                   repetition_penalty=1.3, no_repeat_ngram=3,
#                   do_sample=True):
#     model.eval()
#     ids = tokenizer.encode(prompt, add_special_tokens=False)
#     x = torch.tensor([ids], dtype=torch.long, device=device)
#     plen = x.shape[1]

#     eos = tokenizer.eos_token_id
#     im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
#     stop = {i for i in [eos, im_end] if i is not None}
#     max_ctx = NEW_CONFIG.get("context_length", 1024)

#     for _ in range(max_new_tokens):
#         inp = x if x.shape[1] <= max_ctx else torch.cat(
#             [x[:, :plen], x[:, -(max_ctx - plen):]], dim=1)
#         logits = model(input_ids=inp,
#                        attention_mask=torch.ones_like(inp))["logits"][:, -1, :].float()

#         # ✅ 重复惩罚：对已出现过的 token 降权
#         if repetition_penalty != 1.0:
#             for t in set(x[0].tolist()):
#                 logits[0, t] = logits[0, t] / repetition_penalty if logits[0, t] > 0 \
#                                else logits[0, t] * repetition_penalty

#         # ✅ 禁止重复 n-gram，直接掐断循环
#         if no_repeat_ngram and x.shape[1] >= no_repeat_ngram:
#             seq = x[0].tolist()
#             prefix = tuple(seq[-(no_repeat_ngram - 1):])
#             banned = {seq[i + no_repeat_ngram - 1]
#                       for i in range(len(seq) - no_repeat_ngram + 1)
#                       if tuple(seq[i:i + no_repeat_ngram - 1]) == prefix}
#             for t in banned:
#                 logits[0, t] = float("-inf")

#         if do_sample:
#             logits = logits / temperature
#             v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
#             logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
#             srt, idx = torch.sort(logits, descending=True)
#             p = torch.softmax(srt, -1)
#             rm = (torch.cumsum(p, -1) - p) > top_p
#             srt = srt.masked_fill(rm, float("-inf"))
#             logits = torch.empty_like(logits).scatter_(1, idx, srt)
#             nxt = torch.multinomial(torch.softmax(logits, -1), 1)
#         else:
#             nxt = logits.argmax(-1, keepdim=True)

#         x = torch.cat([x, nxt], dim=1)
#         if nxt.item() in stop:
#             break

#     return tokenizer.decode(x[0, plen:].tolist(), skip_special_tokens=True)

# # base 模型 → 裸文本续写（推荐）
# # print(generate_text(model, "孙悟空三打白骨精", max_new_tokens=150))

# # # SFT 后的模型 → 严格 ChatML
# # p = tokenizer.apply_chat_template(
# #     [{"role":"system","content":"你是熟读西游记的助理"},
# #      {"role":"user","content":"孙悟空三打白骨精"}],
# #     tokenize=False, add_generation_prompt=True)
# # print(generate_text(model, p))

# %% [code] {"execution":{"execution_failed":"2026-11-27T02:28:46.013Z"}}
# # base 模型 → 裸文本续写（推荐）
# print(generate_text(model, "孙悟空三打白骨精", max_new_tokens=150))

# # SFT 后的模型 → 严格 ChatML
# p = tokenizer.apply_chat_template(
#     [{"role":"system","content":"你是熟读西游记的助理"},
#      {"role":"user","content":"孙悟空三打白骨精"}],
#     tokenize=False, add_generation_prompt=True)
# print(generate_text(model, p))

# %% [code] {"jupyter":{"outputs_hidden":false},"execution":{"execution_failed":"2026-11-27T02:28:46.013Z"}}
# prompt = "<|persona|>你熟读红楼梦,西游记,水浒传,三国演义,聊斋志异,喻世明言,警世通言,醒世恒言,初刻拍案惊奇，二刻拍案惊奇，回答尽量贴合原著，语言偏古风简洁，依据书中内容作答。<|user|>贾宝玉<|bot|>"
# result = generate_text(model, prompt, max_new_tokens=500)
# print(result)

# %% [code] {"execution":{"execution_failed":"2026-11-27T02:28:46.013Z"}}
# @torch.no_grad()
# def generate_text(model, prompt, max_new_tokens=150,
#                   temperature=0.8, top_k=40, top_p=0.9,
#                   repetition_penalty=1.3, no_repeat_ngram=3,
#                   do_sample=True):
#     model.eval()
#     ids = tokenizer.encode(prompt, add_special_tokens=False)
#     x = torch.tensor([ids], dtype=torch.long, device=device)
#     plen = x.shape[1]

#     eos = tokenizer.eos_token_id
#     im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
#     stop = {i for i in [eos, im_end] if i is not None}
#     max_ctx = NEW_CONFIG.get("context_length", 1024)

#     for _ in range(max_new_tokens):
#         inp = x if x.shape[1] <= max_ctx else torch.cat(
#             [x[:, :plen], x[:, -(max_ctx - plen):]], dim=1)
#         logits = model(input_ids=inp,
#                        attention_mask=torch.ones_like(inp))["logits"][:, -1, :].float()

#         # ✅ 重复惩罚：对已出现过的 token 降权
#         if repetition_penalty != 1.0:
#             for t in set(x[0].tolist()):
#                 logits[0, t] = logits[0, t] / repetition_penalty if logits[0, t] > 0 \
#                                else logits[0, t] * repetition_penalty

#         # ✅ 禁止重复 n-gram，直接掐断循环
#         if no_repeat_ngram and x.shape[1] >= no_repeat_ngram:
#             seq = x[0].tolist()
#             prefix = tuple(seq[-(no_repeat_ngram - 1):])
#             banned = {seq[i + no_repeat_ngram - 1]
#                       for i in range(len(seq) - no_repeat_ngram + 1)
#                       if tuple(seq[i:i + no_repeat_ngram - 1]) == prefix}
#             for t in banned:
#                 logits[0, t] = float("-inf")

#         if do_sample:
#             logits = logits / temperature
#             v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
#             logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
#             srt, idx = torch.sort(logits, descending=True)
#             p = torch.softmax(srt, -1)
#             rm = (torch.cumsum(p, -1) - p) > top_p
#             srt = srt.masked_fill(rm, float("-inf"))
#             logits = torch.empty_like(logits).scatter_(1, idx, srt)
#             nxt = torch.multinomial(torch.softmax(logits, -1), 1)
#         else:
#             nxt = logits.argmax(-1, keepdim=True)

#         x = torch.cat([x, nxt], dim=1)
#         if nxt.item() in stop:
#             break

#     return tokenizer.decode(x[0, plen:].tolist(), skip_special_tokens=True)


# %% [code] {"execution":{"execution_failed":"2026-11-27T02:28:46.013Z"}}
# # base 模型 → 裸文本续写（推荐）
# print(generate_text(model, "孙悟空三打白骨精", max_new_tokens=150))

# # SFT 后的模型 → 严格 ChatML
# p = tokenizer.apply_chat_template(
#     [{"role":"system","content":"你是熟读西游记的助理"},
#      {"role":"user","content":"孙悟空三打白骨精"}],
#     tokenize=False, add_generation_prompt=True)
# print(generate_text(model, p))

# %% [code] {"execution":{"execution_failed":"2026-11-27T02:28:46.013Z"}}
# sd = torch.load("/kaggle/working/lora_sft_weights10epon.pth", map_location="cpu")
# missing, unexpected = model.load_state_dict(sd, strict=False)
# bad = [k for k in missing if ".lora." in k]
# print("未加载的 LoRA 键:", bad[:5], "多余键:", unexpected[:5])
# print("ckpt 张量数:", len(sd))
# # 与模型中实际的 LoRA 参数数对比
# real = [k for k,_ in model.named_parameters() if ".lora." in k]
# print("模型 LoRA 参数数:", len(real))   # 必须相等


# %% [code] {"execution":{"execution_failed":"2026-11-27T02:28:46.013Z"}}
# import copy
# backup = {}
# for n, m in model.named_modules():
#     if isinstance(m, LinearWithLoRA) and ("out_head" in n or "head" in n):
#         backup[n] = m.lora.B.data.clone()
#         m.lora.B.data.zero_()
#         print("已关闭:", n)
# prompt = "周经历如何说服萧韶反邪归正？"
# print(generate_text(model, prompt)[:200])

# # 恢复
# for n, m in model.named_modules():
#     if n in backup: m.lora.B.data.copy_(backup[n])


# %% [code] {"execution":{"execution_failed":"2026-11-27T02:28:46.014Z"}}
# # 1) 保持 out_head 关闭
# for n, m in model.named_modules():
#     if isinstance(m, LinearWithLoRA) and "out_head" in n:
#         m.lora.B.data.zero_()

# # 2) 用训练集原问题 + ChatML
# item = json.load(open(json_path, encoding="utf-8"))[0]
# p = tokenizer.apply_chat_template(
#     [{"role":"system","content":item.get("system","你是一个历史专家")},
#      {"role":"user","content":item["instruction"]}],
#     tokenize=False, add_generation_prompt=True)

# print("【LoRA】", generate_text(model, p
#                               ))
# print("【答案】", item["output"])

# # 3) 顺便扫一下剩余层的 scale
# B_keys = [k for k in sd if k.endswith(".B") and "out_head" not in k]
# psd = dict(model.named_parameters())
# bak = {k: psd[k].data.clone() for k in B_keys}
# for s in [0.0, 0.5, 1.0]:
#     for k in B_keys: psd[k].data.copy_(bak[k]*s)
#     print(f"scale={s}:", generate_text(model, p
#                                     )[:120])
# for k in B_keys: psd[k].data.copy_(bak[k])
