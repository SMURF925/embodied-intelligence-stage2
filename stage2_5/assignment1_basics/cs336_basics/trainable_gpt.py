"""A trainable wrapper for the transformer built in Assignment 1."""

import torch


class TrainableGPT(torch.nn.Module):
    """持有可训练权重，并计算每个位置预测下一 token 的分数。

    __init__：用固定的模型尺寸创建一次权重；不会在每个 batch 重新创建。
    forward：每次接收 token ID，用当前权重返回 logits；不负责反向传播。
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.rope_theta = rope_theta

        # 这两个子模块只负责登记参数；各自的 weight 是不同的可训练张量。
        self.token_embeddings = torch.nn.Module()
        self.lm_head = torch.nn.Module()
        self.ln_final = torch.nn.Module()

        # TODO 1: 登记 token_embeddings.weight，形状 (vocab_size, d_model)。
        self.token_embeddings.weight = torch.nn.Parameter(torch.randn(vocab_size,d_model)*0.02)

        # TODO 2: 登记 lm_head.weight，形状 (vocab_size, d_model)。
        self.lm_head.weight  = torch.nn.Parameter(torch.randn(vocab_size,d_model)*0.02)

        self.ln_final.weight = torch.nn.Parameter(torch.ones(d_model))

        self.layers = torch.nn.ModuleList()
        scale = d_model ** -0.5
        scale1 = d_ff ** - 0.5
        for _ in range(num_layers):
            layer = torch.nn.Module()
            layer.attn = torch.nn.Module()
            layer.attn.q_proj = torch.nn.Module()
            layer.attn.k_proj = torch.nn.Module()
            layer.attn.v_proj = torch.nn.Module()
            layer.attn.output_proj = torch.nn.Module()
            layer.attn.q_proj.weight = torch.nn.Parameter(torch.randn(d_model,d_model)*scale)
            layer.attn.k_proj.weight = torch.nn.Parameter(torch.randn(d_model,d_model)*scale)
            layer.attn.v_proj.weight = torch.nn.Parameter(torch.randn(d_model,d_model)*scale)
            layer.attn.output_proj.weight = torch.nn.Parameter(torch.randn(d_model,d_model)*scale)

            layer.ln1 = torch.nn.Module()
            layer.ln2 = torch.nn.Module()
            layer.ln1.weight = torch.nn.Parameter(torch.ones(d_model))
            layer.ln2.weight = torch.nn.Parameter(torch.ones(d_model))

            layer.ffn = torch.nn.Module()
            layer.ffn.w1 = torch.nn.Module()
            layer.ffn.w2 = torch.nn.Module()
            layer.ffn.w3 = torch.nn.Module()
            layer.ffn.w1.weight = torch.nn.Parameter(torch.randn(d_ff,d_model)*scale)
            layer.ffn.w2.weight = torch.nn.Parameter(torch.randn(d_model,d_ff)*scale1)
            layer.ffn.w3.weight = torch.nn.Parameter(torch.randn(d_ff,d_model)*scale)

            self.layers.append(layer)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """输入 (batch, sequence_length) 的 ID，返回 (batch, sequence_length, vocab_size) 的 logits。"""
        from tests.adapters import run_transformer_lm

        weights = dict(self.named_parameters())
        logits = run_transformer_lm(vocab_size=self.vocab_size,context_length=self.context_length,d_model=self.d_model,
                                    num_layers=self.num_layers,d_ff=self.d_ff,rope_theta=self.rope_theta,num_heads=self.num_heads,
                                    weights=weights,in_indices=token_ids)

        return logits


if __name__ == "__main__":
    model = TrainableGPT(
        vocab_size=256,
        context_length=8,
        d_model=32,
        num_layers=1,
        num_heads=4,
        d_ff=64,
        rope_theta=10000.0,
    )
    for name, parameter in model.named_parameters():
        print(name, tuple(parameter.shape))
    print("registered parameter tensors:", len(list(model.parameters())))
