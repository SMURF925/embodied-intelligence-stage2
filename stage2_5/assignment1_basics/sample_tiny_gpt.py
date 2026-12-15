"""先实现单 token 的贪心生成，再扩展到连续文本采样。"""

import torch

from cs336_basics.tokenizer import Tokenizer
from cs336_basics.trainable_gpt import TrainableGPT


def greedy_next_token(model: TrainableGPT, token_ids: list[int], device: str) -> int:
    """根据非空提示 ID，返回最高分的下一个 token ID。

    输入：token_ids 是已经编码的提示；只使用末尾 context_length 个 ID。
    输出：一个 Python int，范围应在 [0, model.vocab_size) 内。
    不计算 loss、梯度，也不更新模型参数。
    """
    if not token_ids:
        raise ValueError("token_ids must contain at least one token")

    context = token_ids[-model.context_length:]
    input_ids = torch.tensor(context, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        # TODO 1: model(input_ids) 得到形状 (1, T, V) 的 logits。
        logits = model(input_ids)
        # TODO 2: 只取 batch 0、最后一个位置的 V 个分数。
        scores = logits[0][-1]
        # TODO 3: 用最高分的索引作为 Python int 返回。
        return torch.argmax(scores,dim= -1).item()


def generate_token_ids(
    model: TrainableGPT,
    prompt_ids: list[int],
    max_new_tokens: int,
    device: str,
    eos_token_id: int | None = None,
) -> list[int]:
    """从提示开始，逐个生成 token，并返回包含提示的完整 ID 列表。

    输入：prompt_ids 是已有的非空提示；max_new_tokens 是最多新增的 token 数；
    eos_token_id 是可选的结束 ID，生成它后就停止。
    输出：一个新列表，前面是原提示，后面是新生成的 ID；不修改 prompt_ids。
    关联：每一步调用 greedy_next_token，它会截取最后 context_length 个 ID。
    """
    # TODO 1: 检查提示不为空、max_new_tokens 不为负数。
    if  not prompt_ids or max_new_tokens<0:
        raise ValueError("bababa")
    # TODO 2: 复制 prompt_ids，避免修改调用者传入的列表。
    prompt_ids_copy = prompt_ids.copy()
    # TODO 3: 最多循环 max_new_tokens 次；每次调用 greedy_next_token，追加新 ID。
    for _ in range(max_new_tokens):
        new_id = greedy_next_token(model=model,token_ids=prompt_ids_copy,device=device)
        prompt_ids_copy.append(new_id)
        # TODO 4: 若新 ID 等于 eos_token_id，结束循环。
        if new_id == eos_token_id:
            break


    # TODO 5: 返回完整的 ID 列表。
    return prompt_ids_copy


def generate_text(
    model: TrainableGPT,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    device: str,
    eos_token_id: int | None = None,
) -> str:
    """从文字提示生成文字，返回提示和新增内容组成的完整字符串。

    输入：prompt 是非空文字；max_new_tokens 是最多新增的 token 数，
    不是字符数；eos_token_id 可让生成在故事结束 token 处停止。
    输出：解码后的完整文字，类型是 str。
    关联：Tokenizer.encode 把文字变成 ID；generate_token_ids 续写 ID；
    Tokenizer.decode 把完整 ID 列表还原成文字。
    """
    # TODO 1: 用 tokenizer.encode 编码 prompt。
    prompt_ids = tokenizer.encode(prompt)
    # TODO 2: 把得到的 ID 传给 generate_token_ids，连同其他参数一起传入。
    answer_ids = generate_token_ids(model=model,prompt_ids=prompt_ids,max_new_tokens=max_new_tokens,
                                    device=device,eos_token_id=eos_token_id)
    # TODO 3: 用 tokenizer.decode 解码完整 ID 列表，并返回字符串。
    return tokenizer.decode(answer_ids)




if __name__ == "__main__":
    torch.manual_seed(0)
    model = TrainableGPT(
        vocab_size=32,
        context_length=8,
        d_model=16,
        num_layers=1,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
    )
    next_id = greedy_next_token(model, [1, 2, 3, 4, 5], "cpu")
    print("next_token_id:", next_id)
