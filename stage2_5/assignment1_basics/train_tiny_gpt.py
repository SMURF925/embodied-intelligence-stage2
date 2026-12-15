"""用小规模数据验证单步和多步训练，再接入真实语料。"""

import numpy as np
import torch

from cs336_basics.optimizer import AdamW
from cs336_basics.trainable_gpt import TrainableGPT
from tests.adapters import run_cross_entropy, run_get_batch, run_gradient_clipping


def train_step(
    model: TrainableGPT,
    optimizer: AdamW,
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
    max_grad_norm: float | None = None,
) -> float:
    """用一批 token 做一次参数更新，返回更新前这批的平均交叉熵。

    dataset：一维 token ID 数组；model 持有可训练权重。
    optimizer：更新 model 参数的 AdamW；device：本次训练使用的设备。
    max_grad_norm：可选的整体梯度 L2 范数上限；None 表示不裁剪。
    inputs/targets：(batch_size, context_length)，目标比输入后移一个 token。
    logits：(batch_size, context_length, model.vocab_size)。
    """
    optimizer.zero_grad()
    inputs, targets = run_get_batch(dataset, batch_size, context_length, device)
    logits = model(inputs)

    # TODO 1: 合并 logits 的 batch/时间维，保留词表维；targets 展成一维。
    logits = logits.reshape(-1,model.vocab_size)
    targets = targets.reshape(-1)
    # TODO 2: 用展平后的 logits/targets 计算一个标量交叉熵 loss。
    loss = run_cross_entropy(inputs=logits,targets=targets)
    # TODO 3: 从 loss 反向传播，把本轮梯度写入模型参数。
    loss.backward()
    if max_grad_norm is not None:
        # TODO 3.5: 用 run_gradient_clipping 裁剪 model.parameters() 的梯度。
        # 它只改梯度，不会更新模型参数；必须放在 optimizer.step() 之前。
        run_gradient_clipping(model.parameters(),max_grad_norm)

    # TODO 4: 让 optimizer 根据本轮梯度更新模型参数。
    optimizer.step()
    # TODO 5: 返回更新前 loss 的 Python 浮点数。
    return loss.item()


def train_steps(
    model: TrainableGPT,
    optimizer: AdamW,
    dataset: np.ndarray,
    num_steps: int,
    batch_size: int,
    context_length: int,
    device: str,
) -> list[float]:
    """复用同一模型和优化器训练 num_steps 次，返回每步更新前的 loss。"""
    losses: list[float] = []
    for _ in range(num_steps):
        # TODO 1: 用传入的模型、优化器和数据调用一次 train_step。
        loss = train_step(model=model,optimizer=optimizer,dataset=dataset,batch_size=batch_size,
                          context_length=context_length,device=device)
        # TODO 2: 把这一步返回的 loss 加入 losses。
        losses .append(loss)


    return losses


def evaluate_loss(
    model: TrainableGPT,
    validation_ids: np.ndarray,
    context_length: int,
    num_windows: int,
    device: str,
) -> float:
    """在固定的验证窗口上计算平均 loss，不求梯度也不更新参数。

    validation_ids：一维 token ID 数组；每个窗口需要 context_length+1 个 ID。
    num_windows：最多检查多少个不重叠的输入窗口。
    返回：所有检查窗口的平均交叉熵，同一数组重复调用会检查相同位置。
    """
    if context_length < 1 or num_windows < 1:
        raise ValueError("context_length and num_windows must be positive")
    if validation_ids.ndim != 1 or len(validation_ids) <= context_length:
        raise ValueError("validation_ids must be 1D and contain a full window plus target")

    stop = min(num_windows * context_length, len(validation_ids) - context_length)
    losses: list[float] = []
    with torch.no_grad():
        for start in range(0, stop, context_length):
            # TODO 1: 从 validation_ids 取输入 [start:start+T] 和目标 [start+1:start+T+1]。
            input = validation_ids[start:start + context_length]
            target = validation_ids[start+1 : start +context_length+1]
            # TODO 2: 转成 device 上的 long Tensor，并在最前面增加 batch=1 维。
            input = torch.as_tensor(input,dtype=torch.long,device=device).unsqueeze(0)
            target = torch.as_tensor(target,dtype=torch.long,device=device).unsqueeze(0)

            # TODO 3: 前向得到 logits，整理形状后计算交叉熵，记录 Python 浮点 loss。
            logits = model(input).reshape(-1,model.vocab_size)
            target = target.reshape(-1)
            loss = run_cross_entropy(logits,target)
            losses.append(loss.item())

    return sum(losses) / len(losses)


if __name__ == "__main__":
    torch.manual_seed(0)
    # 只用于验证训练代码；重复整数不是自然语言语料。
    demo_dataset = np.arange(128, dtype=np.int64) % 32
    demo_model = TrainableGPT(
        vocab_size=32,
        context_length=8,
        d_model=16,
        num_layers=1,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
    )
    demo_optimizer = AdamW(demo_model.parameters(), lr=1e-3, weight_decay=0.0)
    losses = train_steps(
        demo_model,
        demo_optimizer,
        demo_dataset,
        num_steps=20,
        batch_size=2,
        context_length=5,
        device="cpu",
    )
    print("completed_steps:", len(losses))
    print("first_loss:", losses[0])
    print("last_loss:", losses[-1])
