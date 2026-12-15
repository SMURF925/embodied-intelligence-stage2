"""Day 5 lab: assemble and train a tiny causal language model."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from stage2_5.labs.day03_rope_kv_cache import RoPECachedSelfAttention


@dataclass
class GPTConfig:
    vocab_size: int
    d_model: int = 64
    num_heads: int = 4
    num_layers: int = 2
    mlp_ratio: int = 4


def make_next_token_batch(
    token_ids: Tensor,
    batch_size: int,
    seq_len: int,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample contiguous input/target windows from a 1D token stream."""
    # TODO(Day 5): sample starts and return windows shifted by one token.
    inputs = []
    targets = []

    for b in range(batch_size):
        starts = torch.randint(0,len(token_ids)-seq_len,(1,),generator = generator).item()

        inputs.append(token_ids[starts:starts+seq_len])
        targets.append(token_ids[starts+1:starts+seq_len+1])

    real_inputs = torch.stack(inputs)
    real_targets=torch.stack(targets)
    return real_inputs,real_targets


class CausalTransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attention = RoPECachedSelfAttention(config.d_model, config.num_heads)
        self.norm2 = nn.LayerNorm(config.d_model)
        hidden_dim = config.d_model * config.mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, config.d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        # TODO(Day 5): apply pre-norm attention and MLP residual connections.
        tmp = self.norm1(x)
        output,_,_ = self.attention(tmp)
        x = x + output

        tmp = self.norm2(x)
        tmp = self.mlp(tmp)
        x = x+tmp
        return x




class TinyGPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(
        self,
        input_ids: Tensor,
        targets: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Return logits [B,N,V] and optional cross-entropy loss."""
        # TODO(Day 5): embed, run blocks, project logits, and compute loss.
        x = self.token_embedding(input_ids)
        for block in self.blocks:
            x = block(x)

        tmp = self.final_norm(x)
        logits = self.lm_head(tmp)

        loss = None

        if targets is not None:
            flat_logits = logits.reshape(-1,logits.shape[-1])
            flat_targets = targets.reshape(-1)
            loss = F.cross_entropy(flat_logits, flat_targets)
        return logits,loss


    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> Tensor:
        """Autoregressively append sampled token IDs."""
        # TODO(Day 5): repeatedly sample from the final-position logits.
        for i in range(max_new_tokens):
            logits , _ = self.forward(input_ids,None)
            next_logits = logits[:,-1,:]
            scores = next_logits/temperature

            if top_k is not None:
                k = min(top_k,scores.shape[-1])
                values, indices = torch.topk(scores,k,dim = -1)
                threshold = values[:, -1:]
                mask = scores < threshold
                scores = scores.masked_fill(mask,float("-inf"))
            probabilities = F.softmax(scores,dim=-1)
            next_tokens = torch.multinomial(
                    probabilities,1
                )

            input_ids = torch.cat([input_ids,next_tokens],dim=1)
        return input_ids







def demo() -> None:
    torch.manual_seed(23)
    config = GPTConfig(vocab_size=32, d_model=32, num_heads=4, num_layers=2)
    model = TinyGPT(config)
    data = torch.arange(400) % config.vocab_size
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    for step in range(101):
        inputs, targets = make_next_token_batch(data, batch_size=8, seq_len=16)
        _, loss = model(inputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 20 == 0:
            print(f"step={step:03d} loss={loss.item():.4f}")

    prompt = torch.tensor([[0, 1, 2, 3]])
    print("sample:", model.generate(prompt, max_new_tokens=12, top_k=5))


if __name__ == "__main__":
    demo()
