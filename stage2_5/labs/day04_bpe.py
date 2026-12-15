"""Day 4 lab: a deterministic byte-level BPE tokenizer."""

from collections import Counter


TokenPair = tuple[int, int]


def count_pairs(sequences: list[list[int]]) -> Counter[TokenPair]:
    """Count adjacent token pairs without crossing sequence boundaries."""
    # TODO(Day 4): count every adjacent pair in every sequence.
    counts = Counter()
    for seq in sequences:

        adjacent_pairs = zip(seq,seq[1:])

        counts.update(adjacent_pairs)
    return counts



def merge_pair(sequence: list[int], pair: TokenPair, new_id: int) -> list[int]:
    """Merge non-overlapping occurrences of pair from left to right."""
    # TODO(Day 4): scan left to right and consume two tokens when pair matches.
    index = 0
    result = []

    while index < len(sequence):
        if index +1 < len(sequence) and sequence[index]==pair[0]and sequence[index+1]==pair[1]:
            result.append(new_id)
            index+=2
        else:
            result.append(sequence[index])
            index += 1
    return result


class ByteBPETokenizer:
    def __init__(self) -> None:
        self.vocab: dict[int, bytes] = {index: bytes([index]) for index in range(256)}
        self.merges: list[tuple[int, int, int]] = []

    def train(self, texts: list[str], num_merges: int) -> None:
        """Learn at most num_merges rules from UTF-8 byte sequences."""
        # TODO(Day 4): repeatedly select, record, and apply the most frequent pair.
        sequences = []
        new_id = 256
        for s in texts:
            b = s.encode("utf-8")
            seq = list(b)
            sequences.append(seq)

        for i in range(num_merges):
            counts = count_pairs(sequences)
            if not counts:
            # 没有任何pair可以合并，提前退出
              break
            else:
              best_pair = min(counts, key=lambda p: (-counts[p],p))
              merge = (best_pair[0], best_pair[1],new_id)
              self.merges.append(merge)

              combined = self.vocab[best_pair[0]]+self.vocab[best_pair[1]]
              self.vocab[new_id]=combined


            for index,seq in enumerate(sequences) :

                sequences[index] = merge_pair(seq,best_pair,new_id)


            new_id += 1




    def encode(self, text: str) -> list[int]:
        """Encode text by applying learned merges in training order."""
        # TODO(Day 4): begin with UTF-8 bytes and apply every learned merge.
        token_ids = list(text.encode("utf-8"))

        for best_pairs in self.merges :
            left_id,right_id,new_id=best_pairs
            token_ids = merge_pair(token_ids,(left_id,right_id),new_id)

        return token_ids





    def decode(self, token_ids: list[int]) -> str:
        """Decode token IDs by concatenating their byte strings."""
        # TODO(Day 4): join vocab bytes and decode UTF-8.
        result = []

        for i in token_ids:
            result.append(self.vocab[i])

        combined  = b"".join(result)
        combined = combined.decode("utf-8")
        return combined




def demo() -> None:
    corpus = ["abababab", "hello hello", "你好，具身智能"]
    tokenizer = ByteBPETokenizer()
    tokenizer.train(corpus, num_merges=20)

    for text in corpus:
        token_ids = tokenizer.encode(text)
        print({"text": text, "tokens": token_ids, "decoded": tokenizer.decode(token_ids)})
    print("learned merges:", tokenizer.merges[:10])
    print("vocab size:", len(tokenizer.vocab))

    merge_counts = [0, 10, 30, 60]
    total_bytes = sum(len(text.encode("utf-8")) for text in corpus)

    for count in merge_counts:
        experiment_tokenizer = ByteBPETokenizer()
        experiment_tokenizer.train(corpus, num_merges=count)

        token_lengths = []
        round_trip_checks = []

        for text in corpus:
            token_ids = experiment_tokenizer.encode(text)
            token_lengths.append(len(token_ids))
            decoded = experiment_tokenizer.decode(token_ids)
            round_trip_checks.append(decoded == text)

        total_tokens = sum(token_lengths)
        average_tokens = total_tokens / len(token_lengths)
        bytes_per_token = total_bytes / total_tokens
        round_trip = all(round_trip_checks)

        print({
            "merges": count,
            "vocab_size": len(experiment_tokenizer.vocab),
            "learned_merges": len(experiment_tokenizer.merges),
            "average_tokens": average_tokens,
            "bytes_per_token": bytes_per_token,
            "round_trip": round_trip,
        })

if __name__ == "__main__":
    demo()
