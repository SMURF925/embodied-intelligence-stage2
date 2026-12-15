"""把 TinyStories 文本按故事分成训练集和验证集。"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from cs336_basics.bpe import train_bpe
from cs336_basics.tokenizer import Tokenizer


SPECIAL_TOKEN = "<|endoftext|>"


def save_tokenizer(tokenizer: Tokenizer, output_path: str | Path) -> None:
    """保存 tokenizer 的词表、合并顺序和特殊 token，供下次加载。

    输入：tokenizer 是训练好的 BPE 编码器；output_path 是目标文件路径。
    输出：返回 None，在磁盘创建文件；不保存模型权重。
    关联：Tokenizer 由 vocab、merges、special_tokens 三部分重建；
    模型必须始终使用与训练时相同的 tokenizer。
    """
    # TODO 1: 建立一个 dict，分别存 tokenizer.vocab、merges、special_tokens。
    save = {
        "vocab": tokenizer.vocab,
        "merges":tokenizer.merges,
        "special_tokens" : tokenizer.special_tokens
    }
    # TODO 2: 用 torch.save 将这个 dict 写到 output_path。
    torch.save(save,output_path)


def load_tokenizer(input_path: str | Path) -> Tokenizer:
    """从保存文件重建与训练时相同的 BPE tokenizer。

    输入：input_path 是 save_tokenizer 写出的文件路径。
    输出：一个新的 Tokenizer 对象；其 encode/decode 应与原对象一致。
    关联：先读取保存的 vocab、merges、special_tokens，再传给 Tokenizer。
    只读取自己信任的本地文件。
    """
    # TODO 1: 用 torch.load(input_path, weights_only=True) 读取记录。
    record = torch.load(input_path,weights_only=True)
    # TODO 2: 从记录中取出三项数据，构造并返回 Tokenizer。
    return Tokenizer(record["vocab"],record["merges"],record["special_tokens"])


def split_story_texts(text: str, validation_fraction: float = 0.1) -> tuple[str, str]:
    """输入带故事分隔符的文本，返回互不重叠的训练文本与验证文本。

    最后一部分故事留作验证；返回文本仍包含每个故事后的分隔符。
    validation_fraction 是验证故事所占比例，必须在 0 和 1 之间。
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    # TODO 1: 用 SPECIAL_TOKEN 切成故事，去掉纯空白片段。
    stories = [piece for piece in text.split(SPECIAL_TOKEN) if piece.strip()]
    # TODO 2: 验证至少有两个故事，计算验证故事数（至少 1 个）。
    if len(stories)<2:
        raise ValueError("need at least 2 stories")

    validation_count = max(1,int(len(stories)*validation_fraction))
    # TODO 3: 用切片分成前面的训练故事和最后的验证故事。
    train_stories = stories[:-validation_count]
    validation_stories = stories[-validation_count:]
    # TODO 4: 各自重新拼接分隔符，并在末尾追加一个分隔符后返回。
    train_stories = SPECIAL_TOKEN.join(train_stories) + SPECIAL_TOKEN
    validation_stories = SPECIAL_TOKEN.join(validation_stories) +SPECIAL_TOKEN

    return train_stories,validation_stories


def tokenize_splits(
    train_text: str,
    validation_text: str,
    vocab_size: int,
) -> tuple[Tokenizer, np.ndarray, np.ndarray]:
    """只用训练文本学习 BPE，再用同一 tokenizer 编码两组文本。

    输入：两段带故事分隔符的文本，以及词表大小上限。
    输出：(tokenizer, 一维训练 ID 数组, 一维验证 ID 数组)。
    数组使用 int64，便于交给语言模型的取 batch 函数。
    """
    with TemporaryDirectory() as temp_dir:
        # train_bpe 接受文件路径；临时目录在离开 with 后自动清理。
        train_path = Path(temp_dir) / "train.txt"
        train_path.write_text(train_text, encoding="utf-8")
        # TODO 1: 只从 train_path 训练 vocab 和 merges，保留 SPECIAL_TOKEN。
        bpe = train_bpe(input_path=train_path,vocab_size=vocab_size,special_tokens=[SPECIAL_TOKEN])


    # TODO 2: 用 vocab、merges 和 SPECIAL_TOKEN 创建一个 Tokenizer。
    tokenizer = Tokenizer(bpe[0],bpe[1],special_tokens=[SPECIAL_TOKEN])

    # TODO 3: 用同一个 tokenizer 分别编码 train_text、validation_text。
    encoded_train = tokenizer.encode(train_text)
    encoded_validation = tokenizer.encode(validation_text)
    # TODO 4: 把两个 ID 列表转成 dtype=np.int64 的一维 NumPy 数组并返回。
    return (tokenizer ,
            np.asarray(encoded_train,dtype=np.int64),
            np.asarray(encoded_validation,dtype=np.int64))


if __name__ == "__main__":
    sample_path = Path(__file__).parent / "tests/fixtures/tinystories_sample.txt"
    sample_text = sample_path.read_text(encoding="utf-8")
    train_text, validation_text = split_story_texts(sample_text)
    print("training_stories:", train_text.count(SPECIAL_TOKEN))
    print("validation_stories:", validation_text.count(SPECIAL_TOKEN))
    tokenizer, train_ids, validation_ids = tokenize_splits(
        train_text, validation_text, vocab_size=512
    )
    print("actual_vocab_size:", len(tokenizer.vocab))
    print("training_tokens:", len(train_ids))
    print("validation_tokens:", len(validation_ids))
