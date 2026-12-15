from __future__ import annotations

import os
from collections.abc import Iterable
from typing import IO, Any, BinaryIO

import numpy.typing as npt
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

import math

def run_linear(
    d_in: int,
    d_out: int,
    weights: Float[Tensor, " d_out d_in"],
    in_features: Float[Tensor, " ... d_in"],
) -> Float[Tensor, " ... d_out"]:
    """
    Given the weights of a Linear layer, compute the transformation of a batched input.

    Args:
        in_dim (int): The size of the input dimension
        out_dim (int): The size of the output dimension
        weights (Float[Tensor, "d_out d_in"]): The linear weights to use
        in_features (Float[Tensor, "... d_in"]): The output tensor to apply the function to

    Returns:
        Float[Tensor, "... d_out"]: The transformed output of your linear module.

    中文说明：
        作用：对输入的最后一维做线性变换，前面的批次维度保持不变。
        d_in：每个输入向量的特征数。
        d_out：每个输出向量的特征数。
        weights：权重张量，形状为 (d_out, d_in)。
        in_features：输入张量，形状为 (..., d_in)。
        返回：计算后的张量，形状为 (..., d_out)。
        关联：后续的 Q、K、V 投影也使用同样的线性变换。
    """

    return in_features @ weights.T


def run_embedding(
    vocab_size: int,
    d_model: int,
    weights: Float[Tensor, " vocab_size d_model"],
    token_ids: Int[Tensor, " ..."],
) -> Float[Tensor, " ... d_model"]:
    """
    Given the weights of an Embedding layer, get the embeddings for a batch of token ids.

    Args:
        vocab_size (int): The number of embeddings in the vocabulary
        d_model (int): The size of the embedding dimension
        weights (Float[Tensor, "vocab_size d_model"]): The embedding vectors to fetch from
        token_ids (Int[Tensor, "..."]): The set of token ids to fetch from the Embedding layer

    Returns:
        Float[Tensor, "... d_model"]: Batch of embeddings returned by your Embedding layer.

    中文说明：
        作用：按 token ID 从词向量表中取出对应的向量，不做矩阵乘法。
        vocab_size：词表中的 token 数量，也就是 weights 的行数。
        d_model：每个 token 向量的长度，也就是 weights 的列数。
        weights：词向量表，形状为 (vocab_size, d_model)。
        token_ids：待查询的整数 ID 张量，形状可以是任意前导维度 (... )。
        返回：按原 ID 排列得到的向量，形状为 (..., d_model)。
        关联：tokenizer 产生 ID；本函数将 ID 映射成 Transformer 使用的向量。
    """

    return weights[token_ids]


def run_swiglu(
    d_model: int,
    d_ff: int,
    w1_weight: Float[Tensor, " d_ff d_model"],
    w2_weight: Float[Tensor, " d_model d_ff"],
    w3_weight: Float[Tensor, " d_ff d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a SwiGLU network, return
    the output of your implementation with these weights.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        d_ff (int): Dimensionality of the up-project happening internally to your swiglu.
        w1_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W1
        w2_weight (Float[Tensor, "d_model d_ff"]): Stored weights for W2
        w3_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W3
        in_features (Float[Tensor, "... d_model"]): Input embeddings to the feed-forward layer.

    Returns:
        Float[Tensor, "... d_model"]: Output embeddings of the same shape as the input embeddings.

    中文说明：
        作用：先用 W1、W3 做两条升维投影，将 SiLU(W1(x)) 与 W3(x)
        逐元素相乘，再用 W2 投影回 d_model。
        d_model：输入和最终输出向量的长度。
        d_ff：两条中间投影的向量长度。
        w1_weight、w3_weight：形状均为 (d_ff, d_model) 的升维权重。
        w2_weight：形状为 (d_model, d_ff) 的降维权重。
        in_features：输入张量，形状为 (..., d_model)。
        返回：输出张量，形状仍为 (..., d_model)。
        关联：复用 Linear 的矩阵乘法与 SiLU 的逐元素激活。
    """
    # Example:
    # If your state dict keys match, you can use `load_state_dict()`
    # swiglu.load_state_dict(weights)
    # You can also manually assign the weights
    # swiglu.w1.weight.data = w1_weight
    # swiglu.w2.weight.data = w2_weight
    # swiglu.w3.weight.data = w3_weight
    # 中文：键名一致时可用 load_state_dict 加载；也可逐个设置 w1/w2/w3 的权重。
    a1 = in_features @ w1_weight.T
    a3 = in_features @ w3_weight.T
    hidden = run_silu(a1) * a3
    return hidden @ w2_weight.T


def run_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... values d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """
    Given key (K), query (Q), and value (V) tensors, return
    the output of your scaled dot product attention implementation.

    Args:
        Q (Float[Tensor, " ... queries d_k"]): Query tensor
        K (Float[Tensor, " ... keys d_k"]): Key tensor
        V (Float[Tensor, " ... values d_v"]): Values tensor
        mask (Bool[Tensor, " ... queries keys"] | None): Mask tensor
    Returns:
        Float[Tensor, " ... queries d_v"]: Output of SDPA

    中文说明：
        作用：计算 Q 与 K 的相似度，缩放并遮蔽后得到注意力权重，
        再用权重对 V 加权求和。
        Q：查询张量，形状为 (..., queries, d_k)。
        K：键张量，形状为 (..., keys, d_k)。
        V：值张量，形状为 (..., keys, d_v)。
        mask：可选布尔张量，True 表示允许关注，False 表示屏蔽。
        返回：每个 query 的输出，形状为 (..., queries, d_v)。
        关联：多头注意力会在每个头上调用同一套缩放点积计算。
    """
    q_kt = Q@K.transpose(-1,-2)
    q_kt = q_kt/Q.shape[-1] ** 0.5
    scores = q_kt
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    softmaxed = torch.softmax(scores, dim=-1)
    return softmaxed@V

def run_multihead_self_attention(
    d_model: int,
    num_heads: int,
    q_proj_weight: Float[Tensor, " d_k d_in"],
    k_proj_weight: Float[Tensor, " d_k d_in"],
    v_proj_weight: Float[Tensor, " d_v d_in"],
    o_proj_weight: Float[Tensor, " d_model d_v"],
    in_features: Float[Tensor, " ... sequence_length d_in"],
) -> Float[Tensor, " ... sequence_length d_out"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This function should not use RoPE.
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.

    Returns:
        Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.

    中文说明：
        作用：一次投影得到所有头的 Q、K、V，分头施加因果 mask 并计算
        自注意力，合并各头后用输出权重再投影；此版本不使用 RoPE。
        d_model：输入和最终输出的特征宽度。
        num_heads：注意力头数；每头宽度通常为 d_model // num_heads。
        q_proj_weight、k_proj_weight、v_proj_weight：各自生成全部头的投影权重。
        o_proj_weight：合并各头后使用的输出投影权重。
        in_features：输入张量，形状为 (..., sequence_length, d_model)。
        返回：多头注意力结果，形状仍为 (..., sequence_length, d_model)。
        关联：每个头复用 run_scaled_dot_product_attention。
    """
    leading = in_features.shape[:-2]
    seq_len = in_features.shape[-2]
    head_dim = d_model // num_heads

    Q = (in_features@q_proj_weight.transpose(-1,-2)).reshape(*leading, seq_len, num_heads, head_dim)
    K = (in_features@k_proj_weight.transpose(-1,-2)).reshape(*leading, seq_len, num_heads, head_dim)
    V = (in_features@v_proj_weight.transpose(-1,-2)).reshape(*leading, seq_len, num_heads, head_dim)
    Q=Q.transpose(-2,-3)
    K = K.transpose(-2,-3)
    V = V.transpose(-2,-3)

    mask = torch.tril(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=in_features.device)
    )

    head_outputs = run_scaled_dot_product_attention(Q, K, V, mask)
    merged_heads = head_outputs.transpose(-3, -2).reshape(*leading, seq_len, d_model)
    return merged_heads @ o_proj_weight.transpose(-1, -2)

def run_multihead_self_attention_with_rope(
    d_model: int,
    num_heads: int,
    max_seq_len: int,
    theta: float,
    q_proj_weight: Float[Tensor, " d_k d_in"],
    k_proj_weight: Float[Tensor, " d_k d_in"],
    v_proj_weight: Float[Tensor, " d_v d_in"],
    o_proj_weight: Float[Tensor, " d_model d_v"],
    in_features: Float[Tensor, " ... sequence_length d_in"],
    token_positions: Int[Tensor, " ... sequence_length"] | None = None,
) -> Float[Tensor, " ... sequence_length d_out"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This version of MHA should include RoPE.
    In this case, the RoPE embedding dimension must be the head embedding dimension (d_model // num_heads).
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.
        token_positions (Int[Tensor, " ... sequence_length"] | None): Optional tensor with the positions of the tokens

    Returns:
        Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.

    中文说明：
        作用：像普通多头自注意力一样投影、分头、遮蔽和合头，
        但在计算分数前按 token 位置对每个头的 Q、K 应用 RoPE，不旋转 V。
        d_model：输入和最终输出的特征宽度。
        num_heads：注意力头数；RoPE 使用的维度是每头宽度 d_model // num_heads。
        max_seq_len：RoPE 可预计算的位置上限；本实现也可即时计算。
        theta：RoPE 的频率基数。
        q_proj_weight、k_proj_weight、v_proj_weight：生成全部头的投影权重。
        o_proj_weight：合并各头后的输出投影权重。
        in_features：输入，形状为 (..., sequence_length, d_model)。
        token_positions：可选的真实位置；未给出时使用从 0 开始的序列位置。
        返回：带位置编码的注意力结果，形状与输入相同。
        关联：在 run_multihead_self_attention 的分头流程中调用 run_rope。
    """
    leading = in_features.shape[:-2]
    seq_len = in_features.shape[-2]
    head_dim = d_model // num_heads

    Q = (in_features@q_proj_weight.transpose(-1,-2)).reshape(*leading, seq_len, num_heads, head_dim)
    K = (in_features@k_proj_weight.transpose(-1,-2)).reshape(*leading, seq_len, num_heads, head_dim)
    V = (in_features@v_proj_weight.transpose(-1,-2)).reshape(*leading, seq_len, num_heads, head_dim)
    Q = Q.transpose(-2,-3)
    K = K.transpose(-2,-3)
    V = V.transpose(-2,-3)

    if token_positions is None:
        positions = torch.arange(seq_len, device=in_features.device)
    else:
        positions = token_positions.to(in_features.device)
        if positions.ndim == in_features.ndim - 1:
            positions = positions.unsqueeze(-2)


    Q = run_rope(head_dim, theta, max_seq_len, Q, positions)
    K = run_rope(head_dim, theta, max_seq_len, K, positions)

    mask = torch.tril(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=in_features.device)
    )

    head_outputs = run_scaled_dot_product_attention(Q, K, V, mask)
    merged_heads = head_outputs.transpose(-3, -2).reshape(*leading, seq_len, d_model)
    return merged_heads @ o_proj_weight.transpose(-1, -2)



def run_rope(
    d_k: int,
    theta: float,
    max_seq_len: int,
    in_query_or_key: Float[Tensor, " ... sequence_length d_k"],
    token_positions: Int[Tensor, " ... sequence_length"],
) -> Float[Tensor, " ... sequence_length d_k"]:
    """
    Run RoPE for a given input tensor.

    Args:
        d_k (int): Embedding dimension size for the query or key tensor.
        theta (float): RoPE parameter.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        in_query_or_key (Float[Tensor, "... sequence_length d_k"]): Input tensor to run RoPE on.
        token_positions (Int[Tensor, "... sequence_length"]): Tensor of shape (batch_size, sequence_length) with the token positions
    Returns:
        Float[Tensor, " ... sequence_length d_k"]: Tensor with RoPEd input.

    中文说明：
        作用：根据每个 token 的位置，成对旋转 Q 或 K 的最后一维特征。
        d_k：Q/K 的特征宽度，需能分成相邻的二维对。
        theta：控制不同特征对旋转频率的基数，通常为 10000。
        max_seq_len：可预计算的位置上限；也可按传入位置即时计算。
        in_query_or_key：待旋转张量，形状为 (..., sequence_length, d_k)。
        token_positions：对应 token 的位置，形状为 (..., sequence_length)。
        返回：旋转后的张量，形状与输入相同。
        关联：带 RoPE 的多头注意力只旋转 Q 和 K，不旋转 V。
    """
    pair_index = torch.arange(d_k//2,device = in_query_or_key.device,dtype = in_query_or_key.dtype)
    frequency = theta ** (-2 * pair_index / d_k)
    angle = token_positions[...,None] * frequency

    even = in_query_or_key[...,0::2]
    odd = in_query_or_key[...,1::2]
    paired = torch.stack([-odd,even],dim=-1)
    rotated =torch.flatten(paired,-2,-1)
    angle = torch.repeat_interleave(angle, repeats=2, dim=-1)

    return in_query_or_key*torch.cos(angle)+rotated*torch.sin(angle)


def run_transformer_block(
    d_model: int,
    num_heads: int,
    d_ff: int,
    max_seq_len: int,
    theta: float,
    weights: dict[str, Tensor],
    in_features: Float[Tensor, " batch sequence_length d_model"],
) -> Float[Tensor, " batch sequence_length d_model"]:
    """
    Given the weights of a pre-norm Transformer block and input features,
    return the output of running the Transformer block on the input features.

    This function should use RoPE.
    Depending on your implementation, you may simply need to pass the relevant args
    to your TransformerBlock constructor, or you may need to initialize your own RoPE
    class and pass that instead.

    Args:
        d_model (int): The dimensionality of the Transformer block input.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation.
            The keys of this dictionary are:
            - `attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is (d_model, d_model).
            - `ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
        in_features (Float[Tensor, "batch sequence_length d_model"]):
            Tensor to run your implementation on.

    Returns:
        Float[Tensor, "batch sequence_length d_model"] Tensor with the output of
        running the Transformer block on the input features while using RoPE.

    中文说明：
        作用：执行一个前置归一化的 Transformer block，包含注意力和前馈层，
        每个子层的输出都与其输入做残差相加。
        d_model：输入、输出及残差通路的特征宽度。
        num_heads：注意力头数；d_ff：SwiGLU 的中间宽度。
        max_seq_len、theta：传给注意力中的 RoPE。
        weights：本层权重字典，含 ln1/ln2、attn 和 ffn 的权重。
        in_features：输入，形状为 (batch, sequence_length, d_model)。
        返回：block 输出，形状与输入相同。
        关联：先调用 RMSNorm 和带 RoPE 的多头注意力，再调用 RMSNorm 和 SwiGLU。
        注意：实际测试权重中 w1/w3 为 (d_ff, d_model)，
        w2 为 (d_model, d_ff)，与上方英文的 FFN shape 描述不同。
    """
    norm = run_rmsnorm(d_model=d_model,eps=1e-5,weights=weights["ln1.weight"],in_features=in_features)
    attn_output = run_multihead_self_attention_with_rope(
        d_model=d_model,num_heads=num_heads,max_seq_len=max_seq_len,theta=theta,
        q_proj_weight=weights["attn.q_proj.weight"],k_proj_weight=weights["attn.k_proj.weight"],
        v_proj_weight=weights["attn.v_proj.weight"],o_proj_weight=weights["attn.output_proj.weight"],
        in_features=norm)
    h = attn_output+in_features

    norm = run_rmsnorm(d_model=d_model,eps=1e-5,weights=weights["ln2.weight"],in_features=h)
    SwiGLU = run_swiglu(d_model=d_model,d_ff=d_ff,w1_weight=weights["ffn.w1.weight"],
                        w2_weight=weights["ffn.w2.weight"],w3_weight=weights["ffn.w3.weight"],
                        in_features=norm)


    return h+SwiGLU


def run_transformer_lm(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    weights: dict[str, Tensor],
    in_indices: Int[Tensor, " batch_size sequence_length"],
) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
    """Given the weights of a Transformer language model and input indices,
    return the output of running a forward pass on the input indices.

    This function should use RoPE.

    Args:
        vocab_size (int): The number of unique items in the output vocabulary to be predicted.
        context_length (int): The maximum number of tokens to process at once.
        d_model (int): The dimensionality of the model embeddings and sublayer outputs.
        num_layers (int): The number of Transformer layers to use.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer (section 3.3).
        rope_theta (float): The RoPE $\\Theta$ parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation. {num_layers} refers to an
            integer between `0` and `num_layers - 1` (the layer index).
            The keys of this dictionary are:
            - `token_embeddings.weight`
                Token embedding matrix. Shape is (vocab_size, d_model).
            - `layers.{num_layers}.attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is ((d_model / num_heads) * num_heads, d_model).
            - `layers.{num_layers}.ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `layers.{num_layers}.ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `layers.{num_layers}.ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ln_final.weight`
                Weights of affine transform for RMSNorm applied to the output of the final transformer block.
                Shape is (d_model, ).
            - `lm_head.weight`
                Weights of the language model output embedding.
                Shape is (vocab_size, d_model).
        in_indices (Int[Tensor, "batch_size sequence_length"]) Tensor with input indices to run the language model on. Shape is (batch_size, sequence_length), where
            `sequence_length` is at most `context_length`.

    Returns:
        Float[Tensor, "batch_size sequence_length vocab_size"]: Tensor with the predicted unnormalized
        next-word distribution for each token.

    中文说明：
        作用：把 token ID 编成向量，依次经过 num_layers 个带 RoPE 的 block，
        最后归一化并投影到整个词表，得到每个位置的预测分数。
        vocab_size：词表大小，也是最终输出最后一维的长度。
        context_length：模型可处理的最大序列长度。
        d_model：每个 token 在模型内部的向量长度。
        num_layers：依次执行的 Transformer block 数量。
        num_heads、d_ff、rope_theta：传给各个 block 的配置。
        weights：模型权重字典；第 i 层的键以 layers.i. 开头。
        in_indices：输入 token ID，形状为 (batch_size, sequence_length)。
        返回：形状为 (batch_size, sequence_length, vocab_size) 的 logits；
        它们尚未经过 softmax，不是概率。
        关联：复用 run_embedding、run_transformer_block、run_rmsnorm 和 run_linear。
        注意：实际测试的 FFN 权重 shape 与上方英文说明有出入，
        以 run_transformer_block 中已经验证的权重方向为准。
    """
    hidden = run_embedding(vocab_size=vocab_size,d_model=d_model,weights=weights["token_embeddings.weight"],token_ids=in_indices)
    for layer_idx in range(num_layers):
        prefix = f"layers.{layer_idx}."
        layer_weights = {}
        for key,weight in weights.items():
            if key.startswith(prefix):
                layer_weights[key.removeprefix(prefix)]=weight
        hidden = run_transformer_block(d_model=d_model,num_heads=num_heads,d_ff=d_ff,max_seq_len=context_length,theta=rope_theta,weights=layer_weights,in_features=hidden)
    norm = run_rmsnorm(d_model=d_model,eps=1e-5,weights=weights["ln_final.weight"],in_features=hidden)
    logits = run_linear(d_in=d_model,d_out=vocab_size,weights=weights["lm_head.weight"],in_features=norm)
    return logits



def run_rmsnorm(
    d_model: int,
    eps: float,
    weights: Float[Tensor, " d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a RMSNorm affine transform,
    return the output of running RMSNorm on the input features.

    Args:
        d_model (int): The dimensionality of the RMSNorm input.
        eps: (float): A value added to the denominator for numerical stability.
        weights (Float[Tensor, "d_model"]): RMSNorm weights.
        in_features (Float[Tensor, "... d_model"]): Input features to run RMSNorm on. Can have arbitrary leading
            dimensions.

    Returns:
        Float[Tensor,"... d_model"]: Tensor of with the same shape as `in_features` with the output of running
        RMSNorm of the `in_features`.

    中文说明：
        作用：沿最后一维求均方根，用它缩放输入，再乘可学习的逐维权重。
        d_model：最后一维的特征数。
        eps：加在均方值上的小正数，避免分母为零。
        weights：长度为 d_model 的逐特征缩放权重，不是矩阵。
        in_features：输入张量，形状为 (..., d_model)。
        返回：归一化并缩放后的张量，形状与输入相同。
        关联：Transformer block 在注意力和前馈层之前使用 RMSNorm。
        计算：均方 = mean(x * x, 最后一维, 保留该维度)；
        输出 = x / sqrt(均方 + eps) * weights。
    """
    mean_square = (in_features * in_features).mean(dim=-1, keepdim=True)
    return in_features / torch.sqrt(mean_square + eps) * weights


def run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    """Given a tensor of inputs, return the output of applying SiLU
    to each element.

    Args:
        in_features(Float[Tensor, "..."]): Input features to run SiLU on. Shape is arbitrary.

    Returns:
        Float[Tensor,"..."]: of with the same shape as `in_features` with the output of applying
        SiLU to each element.

    中文说明：
        作用：对输入中的每个数计算 SiLU(x) = x * sigmoid(x)。
        in_features：待处理的浮点张量，形状不限。
        返回：逐元素计算后的张量，形状与输入完全相同。
        关联：SwiGLU 会先对一条线性投影应用 SiLU，再与另一条投影逐元素相乘。
        sigmoid(x) = 1 / (1 + e^(-x))
        SiLU(x) = x × sigmoid(x)
    """

    return in_features*torch.sigmoid(in_features)

def run_get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Given a dataset (a 1D numpy array of integers) and a desired batch size and
    context length, sample language modeling input sequences and their corresponding
    labels from the dataset.

    Args:
        dataset (np.array): 1D numpy array of integer token IDs in the dataset.
        batch_size (int): Desired batch size to sample.
        context_length (int): Desired context length of each sampled example.
        device (str): PyTorch device string (e.g., 'cpu' or 'cuda:0') indicating the device
            to place the sampled input sequences and labels on.

    Returns:
        Tuple of torch.LongTensors of shape (batch_size, context_length). The first tuple item
        is the sampled input sequences, and the second tuple item is the corresponding
        language modeling labels.

    中文说明：
        作用：从一维 token ID 数据集中随机截取语言模型训练样本。
        dataset：按顺序排列的 token ID 数组。
        batch_size：一次取多少条样本；context_length：每条输入的 token 数。
        device：返回张量所在的设备，例如 cpu 或 cuda:0。
        返回：(inputs, targets)，两者形状均为 (batch_size, context_length)；
        targets 比 inputs 向后错开一个 token，用于预测下一 token。
        关联：训练循环将 inputs 送入模型，并用 targets 计算交叉熵。
    """
    up_end = len(dataset) - context_length
    inputs = []
    targets = []
    for _ in range(batch_size):
        start = torch.randint(0, up_end, (1,)).item()
        input_window = torch.tensor(
            dataset[start:start + context_length], dtype=torch.long, device=device
        )
        target_window = torch.tensor(
            dataset[start + 1:start + context_length + 1], dtype=torch.long, device=device
        )
        inputs.append(input_window)
        targets.append(target_window)
    return torch.stack(inputs), torch.stack(targets)



def run_softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    """
    Given a tensor of inputs, return the output of softmaxing the given `dim`
    of the input.

    Args:
        in_features (Float[Tensor, "..."]): Input features to softmax. Shape is arbitrary.
        dim (int): Dimension of the `in_features` to apply softmax to.

    Returns:
        Float[Tensor, "..."]: Tensor of with the same shape as `in_features` with the output of
        softmax normalizing the specified `dim`.

    中文说明：
        作用：沿指定维度把分数转换为非负、总和为 1 的权重。
        in_features：任意形状的输入分数张量。
        dim：在哪一维归一化；注意力通常沿 key 维，即最后一维。
        返回：形状与输入相同的权重张量。
        关联：注意力权重可由本函数计算；语言模型的 logits 本身不必先 softmax。
    """
    largest = in_features.max(dim=dim,keepdim=True).values
    shifted = in_features - largest
    exp = torch.exp(shifted)
    denominator = exp.sum(dim=dim,keepdim=True)
    return exp/denominator



def run_cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    """Given a tensor of inputs and targets, compute the average cross-entropy
    loss across examples.

    Args:
        inputs (Float[Tensor, "batch_size vocab_size"]): inputs[i][j] is the
            unnormalized logit of jth class for the ith example.
        targets (Int[Tensor, "batch_size"]): Tensor of shape (batch_size,) with the index of the correct class.
            Each value must be between 0 and `num_classes - 1`.

    Returns:
        Float[Tensor, ""]: The average cross-entropy loss across examples.

    中文说明：
        作用：根据每条样本的正确类别，计算平均交叉熵损失。
        inputs：形状为 (batch_size, vocab_size) 的未归一化 logits。
        targets：形状为 (batch_size,) 的正确 token ID，每条样本一个。
        返回：一个标量张量，表示整个 batch 的平均损失。
        关联：训练时可把模型输出展平后与下一 token 标签一起传入。
    """
    m = inputs.max(dim=-1).values
    shifted = inputs - m[:,None]
    rows = torch.arange(inputs.shape[0],device=inputs.device)
    tmp = m + torch.log(torch.sum(torch.exp(shifted),dim=-1))

    return torch.mean(tmp-inputs[rows, targets],dim=-1)



def run_gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """Given a set of parameters, clip their combined gradients to have l2 norm at most max_l2_norm.

    Args:
        parameters (Iterable[torch.nn.Parameter]): collection of trainable parameters.
        max_l2_norm (float): a positive value containing the maximum l2-norm.

    The gradients of the parameters (parameter.grad) should be modified in-place.

    中文说明：
        作用：若所有参数梯度合起来的 L2 范数超过上限，就按同一比例缩小。
        parameters：需要检查梯度的可训练参数集合。
        max_l2_norm：允许的最大整体梯度范数，须为正数。
        返回：None；直接原地修改各参数的 .grad，不修改参数值。
        关联：训练循环应在反向传播之后、优化器更新之前调用。
    """
    grad_sum = []
    for parameter in parameters:
        if parameter.grad is not None:
            grad_sum .append(parameter.grad)
    squared_sum = 0.0
    for grad in grad_sum:
        squared_sum+= (grad*grad).sum()

    if not grad_sum:
        return

    norm = squared_sum.sqrt()
    if norm > max_l2_norm:
        scale = max_l2_norm/(norm + 1e-6)
    else:
        return
    for grad in grad_sum:
        grad.mul_(scale)

def get_adamw_cls() -> Any:
    """
    Returns a torch.optim.Optimizer that implements AdamW.

    中文说明：
        作用：提供本作业的 AdamW 优化器实现给官方测试。
        输入：无。
        返回：可用于创建优化器实例的 AdamW 类，不是已经创建的实例。
        关联：训练循环用该类构造优化器并更新模型参数。
    """
    from cs336_basics.optimizer import AdamW
    return AdamW


def run_get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    """
    Given the parameters of a cosine learning rate decay schedule (with linear
    warmup) and an iteration number, return the learning rate at the given
    iteration under the specified schedule.

    Args:
        it (int): Iteration number to get learning rate for.
        max_learning_rate (float): alpha_max, the maximum learning rate for
            cosine learning rate schedule (with warmup).
        min_learning_rate (float): alpha_min, the minimum / final learning rate for
            the cosine learning rate schedule (with warmup).
        warmup_iters (int): T_w, the number of iterations to linearly warm-up
            the learning rate.
        cosine_cycle_iters (int): T_c, the number of cosine annealing iterations.

    Returns:
        Learning rate at the given iteration under the specified schedule.

    中文说明：
        作用：按当前迭代次数读取学习率；先线性预热，再余弦下降，最后保持下限。
        it：当前迭代编号。
        max_learning_rate：预热结束时的最大学习率。
        min_learning_rate：下降结束后的最小学习率。
        warmup_iters：线性预热持续的迭代数。
        cosine_cycle_iters：余弦下降结束的迭代编号。
        返回：当前迭代应使用的学习率数值。
        关联：训练循环每步用它设置优化器的学习率。
    """
    # 1. 还在预热：计算并返回逐步升高的学习率
    if warmup_iters > 0 and it < warmup_iters:
        # TODO
        return max_learning_rate*(it/warmup_iters)

    # 2. 已经过了下降终点：返回最低学习率
    if it >= cosine_cycle_iters:
        # TODO
        return min_learning_rate

    # 3. 剩下的情况只能是余弦下降阶段
    # TODO：算出当前处于下降区间的什么位置
    state = (it - warmup_iters)/(cosine_cycle_iters - warmup_iters)
    # TODO：用 math.cos 得到曲线上的比例
    scale = (math.cos(math.pi*state)+1 )/2
    # TODO：把比例转换成最高与最低学习率之间的数
    return (max_learning_rate-min_learning_rate) *scale +min_learning_rate


def run_save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    """
    Given a model, optimizer, and an iteration number, serialize them to disk.

    Args:
        model (torch.nn.Module): Serialize the state of this model.
        optimizer (torch.optim.Optimizer): Serialize the state of this optimizer.
        iteration (int): Serialize this value, which represents the number of training iterations
            we've completed.
        out (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialize the model, optimizer, and iteration to.

    中文说明：
        作用：把训练状态保存为 checkpoint，供之后继续训练。
        model：要保存参数的模型；optimizer：要保存状态的优化器。
        iteration：当前已完成的训练迭代次数。
        out：输出路径或可写的二进制文件对象。
        返回：无；序列化内容应包含模型、优化器和迭代次数。
        关联：run_load_checkpoint 从同一格式恢复这些状态。
    """
    record = {
        "model" : model.state_dict(),
        "opt" : optimizer.state_dict(),
        "it" : iteration
    }
    torch.save(
        record,
        out
    )




def run_load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """
    Given a serialized checkpoint (path or file-like object), restore the
    serialized state to the given model and optimizer.
    Return the number of iterations that we previously serialized in
    the checkpoint.

    Args:
        src (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialized checkpoint.
        model (torch.nn.Module): Restore the state of this model.
        optimizer (torch.optim.Optimizer): Restore the state of this optimizer.
    Returns:
        int: the previously-serialized number of iterations.

    中文说明：
        作用：从 checkpoint 恢复模型参数、优化器状态与训练进度。
        src：输入路径或可读的二进制文件对象。
        model：接收保存参数的模型；optimizer：接收保存状态的优化器。
        返回：保存时的迭代次数，便于从正确进度继续训练。
        关联：读取 run_save_checkpoint 写出的同一份序列化数据。
    """
    record = torch.load(
        src,weights_only=True,
    )
    model.load_state_dict(record["model"])
    optimizer.load_state_dict(record["opt"])
    iteration = record["it"]
    return iteration


def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str] | None = None,
) -> Any:
    """Given a vocabulary, a list of merges, and a list of special tokens,
    return a BPE tokenizer that uses the provided vocab, merges, and special tokens.

    Args:
        vocab (dict[int, bytes]): The tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
            to bytes (token bytes)
        merges (list[tuple[bytes, bytes]]): BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
            representing that <token1> was merged with <token2>.
            Merges are ordered by order of creation.
        special_tokens (list[str] | None): A list of string special tokens for the tokenizer. These strings will never
            be split into multiple tokens, and will always be kept as a single token.

    Returns:
        A BPE tokenizer that uses the provided vocab, merges, and special tokens.

    中文说明：
        作用：用已训练好的词表和合并规则创建 BPE tokenizer。
        vocab：token ID 到字节串的映射。
        merges：按训练先后排列的字节对合并规则。
        special_tokens：可选的、必须整体保留的特殊 token 字符串。
        返回：可执行 encode、decode 和 encode_iterable 的 tokenizer 对象。
        关联：run_train_bpe 产出 vocab 与 merges，供本函数构造编码器。
    """
    from cs336_basics.tokenizer import Tokenizer

    return Tokenizer(vocab, merges, special_tokens)


def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.

    中文说明：
        作用：读取语料并训练字节级 BPE，得到词表和有顺序的合并规则。
        input_path：UTF-8 训练语料的文件路径。
        vocab_size：目标词表大小，包含初始字节和特殊 token。
        special_tokens：不拆分、不跨越合并的特殊 token 列表。
        kwargs：适配器接收的额外关键字参数，当前实现未使用。
        返回：(vocab, merges)；vocab 将 ID 映射到 bytes，
        merges 依训练顺序列出每次合并的字节对。
        关联：训练结果可传给 get_tokenizer 完成文本的编码与解码。
    """
    from cs336_basics.bpe import train_bpe

    return train_bpe(input_path, vocab_size, special_tokens)
