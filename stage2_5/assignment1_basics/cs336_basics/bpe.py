"""CS336 Assignment 1 的字节级 BPE 训练实现。"""

import re
from collections import Counter, defaultdict
from pathlib import Path

import regex


PRETOKEN_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def split_special_tokens(text: str, special_tokens: list[str]) -> list[str]:
    """按特殊 token 切开语料，并丢弃特殊 token 本身。

    输入：text 是原始语料；special_tokens 是文档边界等特殊字符串。
    输出：互不跨越特殊 token 边界的普通文本片段列表。
    关联：build_pretoken_counts 会分别处理这些片段，避免跨边界合并。

    示例：
        split_special_tokens("ab<|endoftext|>cd", ["<|endoftext|>"])
        -> ["ab", "cd"]
        split_special_tokens("abc", []) -> ["abc"]
    """
    if not special_tokens :
        return [text]
    pattern = "|".join(re.escape(special_token)for special_token in special_tokens)
    return re.split(pattern,text)


def merge_pair(
    tokens: tuple[bytes, ...], pair: tuple[bytes, bytes]
) -> tuple[bytes, ...]:
    """从左到右合并一个片段中不重叠的指定相邻字节对。

    输入：tokens 是一个预分词片段当前的 bytes token 元组；pair 是选中的两个 token。
    输出：合并后的 bytes token 元组；不会跨片段边界，也不会重叠使用 token。
    关联：train_bpe 和 tokenizer 的单片段编码都会调用本函数。

    示例：
        merge_pair((b"a", b"b", b"a", b"b"), (b"a", b"b"))
        -> (b"ab", b"ab")
        merge_pair((b"a", b"a", b"a"), (b"a", b"a"))
        -> (b"aa", b"a")
    """
    result = []
    i = 0
    while i < len(tokens):
        if i+2<=len(tokens) and tokens[i ] == pair[0] and tokens[i+1] == pair[1]:
            result.append(pair[0]+pair[1])
            i+=2
        else:
            result.append(tokens[i])
            i+=1

    return tuple(result)


def count_pairs(
    pretoken_counts: dict[tuple[bytes, ...], int],
) -> dict[tuple[bytes, bytes], int]:
    """统计整个语料中相邻字节对的出现次数。

    输入：pretoken_counts 把片段的 token 元组映射到该片段在语料中的次数。
    输出：pair -> 总次数；片段内部的每次出现都乘以片段频次，不跨片段计数。
    关联：train_bpe 每轮用这个结果选择下一条 merge 规则。

    示例：
        count_pairs({
            (b"a", b"b", b"a", b"b"): 2,
            (b"a", b"b"): 1,
        })
        -> {(b"a", b"b"): 5, (b"b", b"a"): 2}
    """
    counts = {}
    for tokens,frequency in pretoken_counts.items():
        pairs = list(zip(tokens,tokens[1:]))
        for pair in pairs:

            counts[pair]= counts.get(pair, 0) + frequency
    return counts


def build_pretoken_counts(
    text: str, special_tokens: list[str]
) -> dict[tuple[bytes, ...], int]:
    """把原始语料预分词，统计每种初始字节片段出现几次。

    输入：text 是原始字符串；special_tokens 是不参与 BPE 合并的边界。
    输出：单字节 token 元组 -> 该片段出现次数。
    关联：先调用 split_special_tokens，再用 PRETOKEN_PATTERN 找普通片段；
    每个片段先编码为 UTF-8 字节，之后才交给 count_pairs。

    示例：
        build_pretoken_counts("ab<|endoftext|>ab", ["<|endoftext|>"])
        -> {(b"a", b"b"): 2}
        build_pretoken_counts("a a", [])
        -> {(b"a",): 1, (b" ", b"a"): 1}
    """
    counts = {}
    segments = split_special_tokens(text=text,special_tokens=special_tokens)
    for segment in segments:
        for match in regex.finditer(PRETOKEN_PATTERN, segment):
            piece = match.group()

            tokens = tuple(bytes([b]) for b in piece.encode("utf-8"))
            counts[tokens] = counts.get(tokens, 0) + 1

    return counts


def initial_vocab(special_tokens: list[str]) -> dict[int, bytes]:
    """建立 BPE 训练的初始词表。

    输入：special_tokens 是要作为完整 token 保留的字符串列表。
    输出：ID -> bytes 的词表；ID 0 至 255 是单字节，特殊 token 从 256 开始。
    关联：train_bpe 在此基础上逐轮加入合并后的新 token。
    """
    vocab = {i: bytes([i]) for i in range(256)}

    # {0: b'\x00', 1: b'\x01', 2: b'\x02'}
    special_list = list(enumerate(special_tokens, start=256))
    # [(256, '<x>'), (257, '<y>')]
    for i ,special_token in special_list:
        vocab[i] = special_token.encode("utf-8")
    return vocab

def train_bpe(
    input_path: str | Path, vocab_size: int, special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """从 UTF-8 语料文件训练 BPE 词表与有顺序的合并规则。

    输入：input_path 是文件路径；vocab_size 是包含特殊 token 的词表大小上限；
    special_tokens 是需要整体保留、不能跨越合并的字符串列表。
    输出：(vocab, merges)，其中 vocab 是 ID -> bytes，merges 按学习顺序排列。
    关联：先调用 build_pretoken_counts 和 initial_vocab；每轮选择频率最高的
    pair，只更新含有该 pair 的片段及其相邻对计数。
    """
    text = Path(input_path).read_text(encoding=("utf-8"))
    pretoken_counts = build_pretoken_counts(text=text,special_tokens=special_tokens)
    vocab = initial_vocab(special_tokens=special_tokens)
    merges = []
    if vocab_size == len (vocab):
        return(vocab,merges)

    pair_counts: dict[tuple[bytes, bytes], int] = defaultdict(int)
    pair_owners: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = defaultdict(set)

    def update_pair_stats(tokens: tuple[bytes, ...], frequency: int, sign: int) -> None:
        """增减一个片段的相邻对统计及反向索引。

        输入：tokens 是当前片段；frequency 是它的出现次数；sign 为 +1 或 -1。
        输出：不返回值，直接更新 pair_counts 和 pair_owners。
        关联：合并前移除旧片段的贡献，合并后加入新片段的贡献。
        """
        for pair, occurrences in Counter(zip(tokens, tokens[1:])).items():
            pair_counts[pair] += sign * occurrences * frequency
            if sign > 0:
                pair_owners[pair].add(tokens)
            else:
                pair_owners[pair].discard(tokens)
            if pair_counts[pair] == 0:
                del pair_counts[pair]
                pair_owners.pop(pair, None)

    for tokens, frequency in pretoken_counts.items():
        update_pair_stats(tokens, frequency, 1)

    while len(vocab) < vocab_size and pair_counts:
        best_pair = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
        merges.append(best_pair)

        changed_counts: dict[tuple[bytes, ...], int] = defaultdict(int)
        for tokens in list(pair_owners[best_pair]):
            frequency = pretoken_counts.pop(tokens)
            update_pair_stats(tokens, frequency, -1)
            changed_counts[merge_pair(tokens, best_pair)] += frequency

        for tokens, frequency in changed_counts.items():
            pretoken_counts[tokens] = pretoken_counts.get(tokens, 0) + frequency
            update_pair_stats(tokens, frequency, 1)

        vocab[len(vocab)] = best_pair[0] + best_pair[1]
    return vocab,merges
