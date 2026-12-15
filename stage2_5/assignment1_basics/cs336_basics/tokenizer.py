"""CS336 Assignment 1 的字节级 BPE tokenizer。"""

from collections.abc import Iterable, Iterator

import regex

from .bpe import PRETOKEN_PATTERN, merge_pair


def split_with_special_tokens(text: str, special_tokens: list[str]) -> list[str]:
    """按特殊 token 切分文本，并把特殊 token 保留在结果中。

    输入：text 是完整文本；special_tokens 是需要整体保留的字符串列表。
    输出：普通文本片段与特殊 token 交替组成的字符串列表。
    关联：与训练用的 split_special_tokens 不同，编码时必须保留特殊 token。

    示例：
        split_with_special_tokens("ab<|endoftext|>cd", ["<|endoftext|>"])
        -> ["ab", "<|endoftext|>", "cd"]

    若两个特殊 token 有前缀重叠，应优先匹配较长者。
    """
    # TODO：转义并按长度优先排列特殊 token，再用捕获组切分。
    if  not special_tokens:
        return [text]

    ordered = sorted(special_tokens, key=len, reverse=True)

    escaped = [regex.escape(token) for token in ordered]
    pattern = "(" + "|".join(escaped) + ")"
    return regex.split(pattern,text)



def pending_special_prefix_length(text: str, special_tokens: list[str]) -> int:
    """找出文本末尾可能继续长成特殊 token 的最长前缀长度。

    输入：text 是当前缓冲字符串；special_tokens 是可识别的特殊 token。
    输出：需要暂存的末尾字符数；若没有这样的前缀，返回 0。
    关联：encode_iterable 用它避免跨块特殊 token 被提前输出。

    示例：
        pending_special_prefix_length("ab<", ["<x>"]) -> 1
        pending_special_prefix_length("ab<x>", ["<x>", "<x><x>"]) -> 3
        pending_special_prefix_length("ab<x>cd", ["<x>", "<x><x>"]) -> 0
    """
    # TODO：比较 text 的末尾与各特殊 token 的真前缀，返回最长匹配长度。
    pre_texts = []
    num = 0
    for token in special_tokens:
        tmp =""
        for i in range(len(token)-1):
            tmp+=token[i]
            pre_texts.append(tmp)
    for i in range(len(text)):
        i+=1

        if text[-i:] in pre_texts:
            num = i

    return num






def scan_text_pieces(text: str, special_tokens: list[str]) -> list[tuple[str, bool]]:
    """把文本拆成普通预分词片段与特殊 token，并标出各自类型。

    输入：text 是当前缓冲字符串；special_tokens 是需整体保留的字符串。
    输出：(片段字符串, 是否为特殊 token) 的有序列表。
    关联：先由 split_with_special_tokens 保留特殊 token；普通部分再按
    PRETOKEN_PATTERN 预分词，供 encode_iterable 决定何时输出。

    示例：
        scan_text_pieces("ab<x>cd", ["<x>"])
        -> [("ab", False), ("<x>", True), ("cd", False)]
    """
    # TODO：跳过空片段；特殊 token 直接标 True，普通片段逐个预分词并标 False。
    tokens = split_with_special_tokens(text=text,special_tokens=special_tokens)
    result = []
    for token in tokens:
        if token in special_tokens:
            result.append((token,True))
        else:
            for match in regex.finditer(PRETOKEN_PATTERN,token):
                    result.append((match.group(),False))


    return result


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,

    ) -> None:
        """保存训练得到的词表和合并规则，建立 bytes 到 ID 的反查表。

        输入：vocab 是 ID -> bytes；merges 是按训练顺序排列的字节对；
        special_tokens 是可选的、需要整体编码的字符串列表。
        输出：初始化对象本身，不返回编码结果。
        """

        self.vocab = dict(vocab)
        self.merges = list(merges)
        self.special_tokens = list(special_tokens or [])
        for token in self.special_tokens:
            token_bytes = token.encode("utf-8")
            if token_bytes not in self.vocab.values():
                self.vocab[len(self.vocab)] = token_bytes

        self.bytes_to_id =  {token_bytes: token_id for token_id, token_bytes in self.vocab.items()}
        self.rank = {pair: index for index, pair in enumerate(merges)}

    def decode(self, ids: list[int]) -> str:
        """将 ID 列表还原为字符串。

        输入：ids 是 token ID 列表；输出：解码后的 str。
        先查词表并拼接所有 bytes，再统一解码；无效 UTF-8 用替换字符表示。
        """

        parts = [self.vocab[i]for i in ids]
        return b"".join(parts).decode("utf-8",errors="replace")

    def _encode_pretoken(self, piece: str) -> list[int]:
        """编码一个普通预分词片段，不处理特殊 token。

        输入：piece 是预分词得到的一个字符串片段；输出：该片段的 ID 列表。
        流程：UTF-8 字节 -> 单字节 token -> 依次执行 merge_pair -> 查 bytes_to_id。
        示例：词表 {0: b"a", 1: b"b", 2: b"ab"} 和规则 [(b"a", b"b")]
        会把 "abab" 编成 [2, 2]。
        """
        tokens = tuple(bytes([b]) for b in piece.encode("utf-8"))

        while len(tokens) > 1:
            best_pair = None
            best_rank = float("inf")

            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                rank = self.rank.get(pair)
                if rank is not None and rank < best_rank:
                    best_pair = pair
                    best_rank = rank

            if best_pair is None:
                break

            tokens = merge_pair(tokens, best_pair)

        return [self.bytes_to_id[token] for token in tokens]



    def encode(self, text: str) -> list[int]:
        """将完整文本编码为 ID 列表。

        输入：text 是完整字符串；输出：按原文顺序排列的 token ID。
        流程：split_with_special_tokens 保留特殊片段；特殊 token 直接查
        bytes_to_id，普通片段再按 PRETOKEN_PATTERN 预分词并交给
        _encode_pretoken。decode 会反向还原这些 ID。
        """
        text = split_with_special_tokens(text=text,special_tokens=self.special_tokens)
        tokens = [ ]
        for segment in text:
            if segment  in self.special_tokens :
                tokens.append(self.bytes_to_id[segment.encode("utf-8")])
            else:
                for match in regex.finditer(PRETOKEN_PATTERN,segment):
                    tokens.extend(self._encode_pretoken(match.group()))
        return tokens

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """惰性编码字符串片段序列，逐个产出 ID。

        输入：iterable 可逐次提供字符串，例如文件对象；输出：ID 迭代器。
        关联：用 scan_text_pieces 区分普通片段和特殊 token；只在结尾
        复用 encode，避免一次读入整个大文件。
        """
        buffer = ""
        for chunk in iterable:

            buffer += chunk
            safe_end = len(buffer)- pending_special_prefix_length(buffer,self.special_tokens)
            consumed = 0
            pieces = scan_text_pieces(buffer,self.special_tokens)

            if not pieces:
                continue

            for piece in pieces[:-1]:
                if consumed +len(piece[0])>safe_end:
                    break

                if not piece[1]:

                    yield from self._encode_pretoken(piece=piece[0])
                else:

                    yield self.bytes_to_id[piece[0].encode("utf-8")]
                consumed+= len(piece[0])
            buffer = buffer[consumed:]


        yield from self.encode(buffer)
