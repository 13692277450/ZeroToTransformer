import torch
ckpt_file = r"ckpt\gstep_2\cnLiteral.pth"
st = torch.load(ckpt_file, map_location="cpu", weights_only=True)
print("2里面的keys：")
for k in st.keys():
    print(k)

import torch
ckpt_file = r"ckpt\gstep_4\cnLiteral.pth"
st = torch.load(ckpt_file, map_location="cpu", weights_only=True)
print("4里面的keys：")
for k in st.keys():
    print(k)

import torch

p1 = torch.load(r"ckpt\gstep_2\cnLiteral.pth", map_location="cpu", weights_only=True)
p2 = torch.load(r"ckpt\gstep_4\cnLiteral.pth", map_location="cpu", weights_only=True)

# 随便拿第一个权重对比
k = list(p1.keys())[0]
diff = torch.sum(torch.abs(p1[k] - p2[k]))
print(f"参数 {k} 差值总和：{diff.item()}")
