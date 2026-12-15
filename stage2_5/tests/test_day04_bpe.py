from stage2_5.labs.day04_bpe import ByteBPETokenizer, count_pairs, merge_pair


def test_count_pairs_respects_sequence_boundaries() -> None:
    counts = count_pairs([[1, 2, 1], [1, 2]])
    assert counts[(1, 2)] == 2
    assert counts[(2, 1)] == 1
    assert counts[(1, 1)] == 0


def test_merge_pair_is_left_to_right_and_non_overlapping() -> None:
    assert merge_pair([1, 1, 1], (1, 1), 9) == [9, 1]
    assert merge_pair([1, 2, 1, 2], (1, 2), 8) == [8, 8]


def test_first_merge_is_deterministic() -> None:
    tokenizer = ByteBPETokenizer()
    tokenizer.train(["abababab"], num_merges=1)
    assert tokenizer.merges[0][:2] == (ord("a"), ord("b"))
    assert tokenizer.encode("abababab") == [256, 256, 256, 256]


def test_round_trip_multilingual_text() -> None:
    tokenizer = ByteBPETokenizer()
    tokenizer.train(["hello", "你好，世界"], num_merges=20)
    for text in ["hello", "你好，世界", "AI + robot!"]:
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_more_merges_do_not_lengthen_training_text() -> None:
    text = "low lower lowest low"
    short = ByteBPETokenizer()
    long = ByteBPETokenizer()
    short.train([text], num_merges=0)
    long.train([text], num_merges=20)
    assert len(long.encode(text)) <= len(short.encode(text))
