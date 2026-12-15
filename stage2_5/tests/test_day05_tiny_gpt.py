import torch

from stage2_5.labs.day05_tiny_gpt import GPTConfig, TinyGPT, make_next_token_batch


def test_next_token_batch_is_shifted_by_one() -> None:
    data = torch.arange(30)
    generator = torch.Generator().manual_seed(0)
    inputs, targets = make_next_token_batch(data, 4, 6, generator)
    assert inputs.shape == targets.shape == (4, 6)
    assert torch.equal(inputs[:, 1:], targets[:, :-1])


def test_forward_shapes_and_finite_loss() -> None:
    torch.manual_seed(0)
    model = TinyGPT(GPTConfig(vocab_size=20, d_model=16, num_heads=4, num_layers=1))
    inputs = torch.randint(0, 20, (2, 5))
    logits, loss = model(inputs, inputs)
    assert logits.shape == (2, 5, 20)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_future_token_does_not_change_earlier_logits() -> None:
    torch.manual_seed(1)
    model = TinyGPT(GPTConfig(vocab_size=20, d_model=16, num_heads=4, num_layers=1))
    first = torch.tensor([[1, 2, 3, 4]])
    second = torch.tensor([[1, 2, 3, 9]])
    first_logits, _ = model(first)
    second_logits, _ = model(second)
    assert torch.allclose(first_logits[:, :3], second_logits[:, :3], atol=1e-6)


def test_generate_appends_valid_token_ids() -> None:
    torch.manual_seed(2)
    model = TinyGPT(GPTConfig(vocab_size=12, d_model=16, num_heads=4, num_layers=1))
    prompt = torch.tensor([[1, 2, 3]])
    generated = model.generate(prompt, max_new_tokens=4, temperature=0.8, top_k=5)
    assert generated.shape == (1, 7)
    assert generated.min() >= 0
    assert generated.max() < 12


def test_embedding_and_lm_head_share_weights() -> None:
    model = TinyGPT(GPTConfig(vocab_size=10, d_model=8, num_heads=2, num_layers=1))
    assert model.token_embedding.weight is model.lm_head.weight
