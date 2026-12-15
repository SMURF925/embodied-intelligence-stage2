"""用较大的本地 TinyStories 样本准备可恢复的训练实验。"""

from pathlib import Path

import numpy as np

from cs336_basics.optimizer import AdamW
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.trainable_gpt import TrainableGPT
from prepare_tinystories import (
    load_tokenizer,
    save_tokenizer,
    split_story_texts,
    tokenize_splits,
)
from tests.adapters import run_save_checkpoint,run_load_checkpoint
from train_tiny_gpt import evaluate_loss, train_step


def prepare_training_data(
    source_path: Path,
    tokenizer_path: Path,
    vocab_size: int,
) -> tuple[Tokenizer, np.ndarray, np.ndarray]:
    """准备训练和验证 ID，并复用已经保存的 tokenizer。

    输入：source_path 是 TinyStories 文本路径；tokenizer_path 是保存文件路径；
    vocab_size 仅在首次训练 tokenizer 时使用，包含特殊 token。
    输出：(tokenizer, 一维训练 ID 数组, 一维验证 ID 数组)。
    关联：split_story_texts 先分训练/验证；tokenize_splits 只在首次训练 BPE；
    load_tokenizer/save_tokenizer 保证后续运行沿用同一套 token ID 映射。
    """
    text = source_path.read_text(encoding="utf-8")
    train_text, validation_text = split_story_texts(text)

    if tokenizer_path.exists():
        # TODO 1: 加载已有 tokenizer，分别编码两段文本。
        # 把两个 ID 列表转换成 dtype=np.int64 的一维 np.ndarray。
        tokenizer = load_tokenizer(tokenizer_path)

        train_ids = np.asarray(tokenizer.encode(train_text),dtype=np.int64)
        validation_ids = np.asarray(tokenizer.encode(validation_text),dtype=np.int64)

    else:
        # TODO 2: 用 tokenize_splits 训练 BPE 并编码两段文本。
        # 保存 tokenizer；父目录可能还不存在。
        tokenizer,train_ids,validation_ids = tokenize_splits(train_text,
                                                             validation_text,vocab_size=vocab_size)
        tokenizer_path.parent.mkdir(parents = True,exist_ok=True)
        save_tokenizer(tokenizer=tokenizer,output_path=tokenizer_path)

    return tokenizer, train_ids, validation_ids


def train_with_checkpoints(
    model: TrainableGPT,
    optimizer: AdamW,
    train_ids: np.ndarray,
    validation_ids: np.ndarray,
    checkpoint_path: Path,
    start_step: int,
    total_steps: int,
    device: str,
) -> None:
    """从 start_step 继续训练到 total_steps，并定期验证、保存状态。

    输入：model 和 optimizer 是同一轮训练的对象；两个数组分别存训练/验证 ID；
    checkpoint_path 是模型与优化器状态文件；start_step 是已完成的步数；
    total_steps 是目标总步数，不是本次额外增加的步数。
    输出：返回 None；原地更新 model/optimizer，并定期写 checkpoint。
    关联：train_step 每次取一批并更新参数；evaluate_loss 只评估；
    run_save_checkpoint 保存模型、优化器和已完成步数。
    """
    batch_size = 8
    context_length = model.context_length
    max_grad_norm = 1.0
    validation_windows = 128
    validation_every = 100
    checkpoint_every = 500
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for step in range(start_step, total_steps):
        completed = step + 1
        # TODO 1: 调用 train_step，传入 batch_size、context_length、device、max_grad_norm。
        # 把返回的训练 loss 保存为 train_loss。
        train_loss = train_step(model=model,optimizer=optimizer,dataset=train_ids,batch_size=batch_size,context_length=context_length,
                   device=device,max_grad_norm=max_grad_norm)
        # TODO 2: 每到 validation_every 步或最后一步，调用 evaluate_loss 并打印
        # completed、train_loss、validation_loss。
        if completed % validation_every == 0 or completed == total_steps:
            validation_loss = evaluate_loss(model=model,validation_ids=validation_ids,context_length=context_length,
                          num_windows = validation_windows,device=device)
            print ("completed:",completed)
            print("train_loss:",train_loss)
            print("validation_loss:",validation_loss)
        # TODO 3: 每到 checkpoint_every 步或最后一步，调用 run_save_checkpoint；
        # iteration 应是 completed，而不是 step。
        if completed % checkpoint_every == 0 or completed==total_steps :
            run_save_checkpoint(model=model,optimizer=optimizer,iteration=completed,out = checkpoint_path)



if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    source_path = root / "tests/fixtures/tinystories_sample_5M.txt"
    tokenizer_path = root.parent / "checkpoints/assignment1_tinystories/tokenizer.pt"
    tokenizer, train_ids, validation_ids = prepare_training_data(
        source_path, tokenizer_path, vocab_size=512
    )
    print("vocab_size:", len(tokenizer.vocab))
    print("train_tokens:", len(train_ids))
    print("validation_tokens:", len(validation_ids))
    model = TrainableGPT(
        vocab_size=len(tokenizer.vocab),
        context_length=64,
        d_model=64,
        d_ff=128,
        rope_theta=10000.0,
        num_heads=4,
        num_layers=2
        )
    optimizer = AdamW(model.parameters(),lr=1e-3, weight_decay=0.0)
    start_step = 0

    checkpoint_path = tokenizer_path.parent / "model.pt"
    if checkpoint_path.exists():
        start_step = run_load_checkpoint(src=checkpoint_path,model=model,optimizer=optimizer)
    print("start_step:",start_step)

    train_with_checkpoints(
        model=model,
        optimizer=optimizer,
        train_ids=train_ids,
        validation_ids=validation_ids,
        checkpoint_path=checkpoint_path,
        start_step=start_step,
        total_steps=2000,
        device="cpu")
