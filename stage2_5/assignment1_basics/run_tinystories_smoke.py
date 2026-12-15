"""用本地短故事验证文本编码、训练和固定窗口评估的完整连接。"""

from pathlib import Path

import torch

from cs336_basics.optimizer import AdamW
from cs336_basics.trainable_gpt import TrainableGPT
from prepare_tinystories import SPECIAL_TOKEN, split_story_texts, tokenize_splits
from sample_tiny_gpt import generate_text
from train_tiny_gpt import evaluate_loss, train_steps


if __name__ == "__main__":
    torch.manual_seed(0)
    source = Path(__file__).parent / "tests/fixtures/tinystories_sample.txt"
    train_text, validation_text = split_story_texts(source.read_text(encoding="utf-8"))
    tokenizer, train_ids, validation_ids = tokenize_splits(
        train_text, validation_text, vocab_size=512
    )

    context_length = 8
    model = TrainableGPT(
        vocab_size=len(tokenizer.vocab),
        context_length=context_length,
        d_model=16,
        num_layers=1,
        num_heads=4,
        d_ff=32,
        rope_theta=10000.0,
    )
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)

    prompt = "Once upon a time"
    eos_token_id = tokenizer.bytes_to_id[SPECIAL_TOKEN.encode("utf-8")]
    # TODO 0: 训练前用 generate_text 生成 20 个 token，保存为 sample_before。
    sample_before = generate_text(model=model,tokenizer=tokenizer,prompt=prompt,
                  max_new_tokens=20,device="cpu",eos_token_id=eos_token_id)
    # 传入 prompt、tokenizer、model、device="cpu" 和 eos_token_id。

    # TODO 1: 用 validation_ids 的 8 个固定窗口，记录训练前验证 loss。
    validation_before = evaluate_loss(model=model,validation_ids=validation_ids,
                                      context_length=context_length,
                                      num_windows=8,
                                      device="cpu")
    # TODO 2: 用 train_ids 训练 20 步；batch_size=2，context_length=8，device="cpu"。
    losses = train_steps(model=model,optimizer=optimizer,dataset=train_ids,
                         num_steps=20,batch_size=2,context_length=context_length,
                         device="cpu")
    # TODO 3: 在相同的 validation_ids 窗口上记录训练后验证 loss。
    validation_after = evaluate_loss(model=model,validation_ids=validation_ids,context_length=context_length,
                                     num_windows=8,device="cpu")
    # TODO 4: 用同样参数再次生成，保存为 sample_after。
    #raise NotImplementedError("Connect evaluation, training, and evaluation")
    sample_after = generate_text(model=model,tokenizer=tokenizer,prompt=prompt,
                      max_new_tokens=20,device="cpu",eos_token_id=eos_token_id)

    print("vocab_size:", len(tokenizer.vocab))
    print("train_tokens:", len(train_ids))
    print("validation_tokens:", len(validation_ids))
    print("completed_steps:", len(losses))
    print("first_train_loss:", losses[0])
    print("last_train_loss:", losses[-1])
    print("validation_before:", validation_before)
    print("validation_after:", validation_after)
    # TODO 5: 分别打印 sample_before 和 sample_after。
    print("sample_before:",sample_before)
    print("sample_after:",sample_after)