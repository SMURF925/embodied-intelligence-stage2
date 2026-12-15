"""A one-parameter training probe before building a language model."""

import torch

from cs336_basics.optimizer import AdamW


# 参数是要学习的数；target 是希望它接近的数，不参与训练。
weight = torch.nn.Parameter(torch.tensor(1.0))
target = torch.tensor(3.0)
optimizer = AdamW([weight], lr=0.1, weight_decay=0.0)

optimizer.zero_grad()
loss = (weight - target) ** 2
print("weight_before:", weight.item())
print("loss_before:", loss.item())

# TODO 1: 让 loss 反向传播，把梯度写进 weight.grad。
loss.backward()

print("gradient:", weight.grad.item())

# TODO 2: 让 AdamW 根据 weight.grad 更新 weight。
optimizer.step()

print("weight_after:", weight.item())
print("loss_after:", ((weight - target) ** 2).item())
