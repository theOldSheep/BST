"""
Transformer with sampling augmentation (sticky batch) and gradient augmentation (masking).
Model family: GPT;
Feature selection layers configurable (with attention window mask).
Recurrent inference layers configurable.


References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from dataclasses import dataclass
from lightning.fabric import is_wrapped
from torch.distributed.fsdp import FSDPModule
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from model_base import (
    ModelBase,
    FusedCrossEntropyLoss,
    LayerNorm,
    RotaryPositionEmbedding,
    SwiGLU,
)

@dataclass
class SampGradAugGPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 384
    dtype: torch.dtype = torch.float16
    dropout: float = 0.0
    bias: bool = False
    context_length: int = 0
    use_fused: bool = False
    feature_selection_layers: int = 1
    feature_selection_heads: int = 4
    feature_selection_backward_distance: int = 7
    last_inference_layer: int = 7
    rope_enabled_for_inference: bool = True
    recurrent_inference: bool = False
    n_fixed_embeddings: int = 16
    recurrent_fixed_features: bool = True
    mask_variants_per_sequence: int = 1
    masked_inference_loss_flex_factor: float = 1.0
    masked_inference_loss_flat_factor: float = 0.05
    sticky_batch_round_robin_versions: int = 16
    sticky_batch_size_batch_ratio: float = 0.25

class MLP(nn.Module):
    def __init__(self, config: SampGradAugGPTConfig):
        super().__init__()
        hidden_dim = 8 * config.n_embd / 3
        hidden_dim = 128 * round(hidden_dim / 128)
        self.up = SwiGLU(
            config.n_embd, hidden_dim, bias=config.bias, dtype=config.dtype
        )
        self.down = nn.Linear(
            hidden_dim, config.n_embd, bias=config.bias, dtype=config.dtype
        )
        self.dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = self.down(x)
        x = self.dropout(x)
        return x


class Attention(nn.Module):
    """Highly optimized Attention with decomposed U and V operation matrices and intent-feature casting."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        dropout: float,
        bias: bool,
        n_fixed_embeddings: int,
        provided_fixed_embeddings: bool,
        dtype: torch.dtype,
    ):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by the attention head count")

        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.sqrt_head_dim = math.sqrt(self.head_dim)
        self.sqrt_two_head_dim = math.sqrt(2 * self.head_dim)
        self.n_embd = n_embd
        self.n_fixed_embeddings = n_fixed_embeddings
        self.dtype = dtype

        if not provided_fixed_embeddings:
            self.fixed_features = nn.Parameter(
                torch.empty(1, n_fixed_embeddings, n_embd, dtype=dtype)
            )
        else:
            self.fixed_features = None

        # self.intent = nn.Linear(n_embd, n_embd, bias=bias, dtype=dtype)
        self.value_proj = None
        self.query_proj = nn.Linear(n_embd, n_embd, bias=bias, dtype=dtype)
        self.key_proj = nn.Linear(n_embd, n_embd, bias=bias, dtype=dtype)
        self.value_proj = nn.Linear(n_embd, n_embd, bias=bias, dtype=dtype)

        self.dropout = dropout
        self.resid_dropout = (
            nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        )
        self.out_proj = nn.Linear(n_embd, n_embd, bias=bias, dtype=dtype)
    
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        if not self.flash:
            print(
                "WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0"
            )
        
        if not provided_fixed_embeddings:
            nn.init.normal_(self.fixed_features, mean=0.0, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        fixed_features: Optional[torch.Tensor]
    ) -> torch.Tensor:
        fixed_features_in_effect = (
            fixed_features if fixed_features is not None else self.fixed_features
        )
        if fixed_features_in_effect is None:
            raise ValueError("Fixed feature supplied neither via attn block nor by caller")
        batch_size, seq_len, _ = x.size()
        broadcasted_fixed_features = fixed_features_in_effect.expand(batch_size, -1, -1)
        x = torch.concat( (broadcasted_fixed_features, x), dim=1 )
        seq_len += self.n_fixed_embeddings

        query = self.query_proj(x).view(
            batch_size, seq_len, self.n_head, self.head_dim
        ).transpose(1, 2)

        keys = self.key_proj(x).view(
            batch_size, seq_len, self.n_head, self.head_dim
        ).transpose(1, 2)

        values = self.value_proj(x).view(
            batch_size, seq_len, self.n_head, self.head_dim
        ).transpose(1, 2)

        # Add rot pos emb to "intent" and "feature"
        query, keys = RotaryPositionEmbedding.apply(
            query, keys, (rope[0].unsqueeze(0), rope[1].unsqueeze(0))
        )

        # causal self-attention; Self-attend: (B, Nh, T, Dh) x (B, Nh, Dh, T) -> (B, Nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            if mask is not None:
                mask = mask.view(1, 1, seq_len, seq_len).expand(batch_size, -1, -1, -1)
            attn = torch.nn.functional.scaled_dot_product_attention(
                query=query,
                key=keys,
                value=values,
                attn_mask=mask,
                dropout_p=self.dropout if self.training else 0,
                is_causal=(mask is None),
            )
        else:
            scores = torch.einsum('bhim,bhjm->bhij', query, keys) / self.sqrt_head_dim
            scores = scores.masked_fill(~mask[None, None, :, :], float('-inf'))

            # Softmax into attn scores
            attn_weights = F.softmax(scores, dim=-1)
            # Revisit fwd & back to yield the attention result; batch, head, idx, head_dim
            attn =  torch.einsum('bhij,bhjm->bhim', attn_weights, values)
            # print(f"attn_w: \n{attn_weights}")
            # print(f"attn: \n{attn}")

        output = attn.transpose(1, 2).reshape(
            batch_size, seq_len, self.n_embd)
        output = self.out_proj(output)
        output = self.resid_dropout(output)[
            :, self.n_fixed_embeddings:, :
        ]
        
        return output

class TransformerBlock(nn.Module):
    def __init__(
        self,
        config: SampGradAugGPTConfig,
        n_head: int,
    ):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = Attention(
            config.n_embd,
            n_head,
            config.dropout,
            config.bias,
            config.n_fixed_embeddings,
            config.recurrent_fixed_features,
            config.dtype,
        )
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        fixed_features: Optional[torch.Tensor]
    ) -> torch.Tensor:
        x = x + self.attn(
            self.ln_1(x),
            mask=mask,
            rope=rope,
            fixed_features=fixed_features
        )
        x = x + self.mlp(self.ln_2(x))
        return x


class SampleGradAugmentedTransformer(FusedCrossEntropyLoss, nn.Module):
    def __init__(self, config: SampGradAugGPTConfig):
        super().__init__()
        if config.n_head < 1:
            raise ValueError("n_head must be positive")
        head_dim = config.n_embd // config.n_head
        if config.n_layer < 1:
            raise ValueError("n_layer must be positive")
        if not 0 <= config.feature_selection_layers < config.n_layer:
            raise ValueError(
                "feature_selection_layers must be non-negative and less than n_layer"
            )
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if config.feature_selection_heads < 1:
            raise ValueError("feature_selection_heads must be positive")
        if config.feature_selection_backward_distance < 0:
            raise ValueError(
                "feature_selection_backward_distance must be non-negative"
            )
        if config.n_fixed_embeddings < 0:
            raise ValueError("n_fixed_embeddings must be non-negative")
        if config.n_embd % config.feature_selection_heads != 0:
            raise ValueError(
                "n_embd must be divisible by feature_selection_heads"
            )

        self.config = config
        self.token_embedding = nn.Embedding(
            config.vocab_size + 1, config.n_embd, dtype=config.dtype
        )
        rope_dim = config.n_embd // config.feature_selection_heads
        self.rotary_embedding = RotaryPositionEmbedding(
            max_seq_len=config.block_size + 1,
            head_dim=rope_dim,
            dtype=config.dtype,
        )

        if self.config.recurrent_fixed_features:
            self.fixed_features_encode = nn.Parameter(
                torch.empty(1, config.n_fixed_embeddings, config.n_embd, dtype=config.dtype)
            )
            self.fixed_features_inference = nn.Parameter(
                torch.empty(1, config.n_fixed_embeddings, config.n_embd, dtype=config.dtype)
            )
            self.fixed_features_decode = nn.Parameter(
                torch.empty(1, config.n_fixed_embeddings, config.n_embd, dtype=config.dtype)
            )
        else:
            self.fixed_features_encode = None
            self.fixed_features_inference = None
            self.fixed_features_decode = None

        # If not recurrent, don't init it at all - otherwise Muon will think it's in use
        shared_recurrent_block = (
            TransformerBlock(
                config, config.n_head
            )
            if config.recurrent_inference
            else None
        )
        # Attention layers
        self.transformer = nn.ModuleDict(
            dict(
                feature_selection=nn.ModuleList(
                    [
                        TransformerBlock(
                            config,
                            config.feature_selection_heads,
                        )
                        for _ in range(1, config.feature_selection_layers + 1)
                    ]
                ),
                inference=nn.ModuleList(
                    [
                        shared_recurrent_block
                        if config.recurrent_inference
                        else TransformerBlock(
                            config,
                            config.n_head,
                        )
                        for _ in range(
                            config.feature_selection_layers + 1, self.config.last_inference_layer + 1
                        )
                    ]
                ),
                decode=nn.ModuleList(
                    [
                        TransformerBlock(
                            config,
                            config.n_head,
                        )
                        for _ in range(
                            self.config.last_inference_layer + 1, config.n_layer + 1
                        )
                    ]
                ),
                norm=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        # Heads
        self.lm_head = nn.Linear(
            config.n_embd, config.vocab_size, bias=False, dtype=config.dtype
        )
        self.masked_pred_head = self.lm_head
        # self.masked_pred_head = nn.Linear(
        #     config.n_embd, config.vocab_size, bias=False, dtype=config.dtype
        # )

        self.apply(self._init_weights)
        if self.config.recurrent_fixed_features:
            nn.init.normal_(self.fixed_features_encode, mean=0.0, std=0.02)
            nn.init.normal_(self.fixed_features_inference, mean=0.0, std=0.02)
            nn.init.normal_(self.fixed_features_decode, mean=0.0, std=0.02)

        self.has_sticky_batch = []
        self.sticky_batch = []
        self.sticky_batch_targets = []
        for _ in range(self.config.sticky_batch_round_robin_versions):
            self.has_sticky_batch.append(False)
            self.sticky_batch.append(None)
            self.sticky_batch_targets.append(None)
        self.sticky_batch_round_robin_idx = 0

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self, non_embedding: bool = True) -> int:
        n_params = sum(parameter.numel() for parameter in self.parameters())
        if non_embedding:
            n_params -= self.token_embedding.weight.numel()
        return n_params

    def _feature_selection_mask(
        self, seq_len: int, device: torch.device
    ) -> torch.Tensor:
        aug_to_aug = torch.eye(
            self.config.n_fixed_embeddings,
            self.config.n_fixed_embeddings,
            dtype=torch.bool,
            device=device,
        )
        aug_to_seq = torch.zeros(
            self.config.n_fixed_embeddings,
            seq_len,
            dtype=torch.bool,
            device=device,
        )
        positions = torch.arange(seq_len, device=device)
        dists = positions[:, None] - positions[None, :] # i - j
        seq_to_seq = (dists >= 0) & (
            dists <= self.config.feature_selection_backward_distance
        )
        seq_to_aug = torch.ones(
            seq_len,
            self.config.n_fixed_embeddings,
            dtype=torch.bool,
            device=device,
        )
        concatenated = torch.cat((
            torch.cat((aug_to_aug, aug_to_seq), dim=-1),
            torch.cat((seq_to_aug, seq_to_seq), dim=-1)
        ), dim=0)
        return concatenated

    def _inference_mask(
        self, seq_len: int, device: torch.device
    ) -> torch.Tensor:
        aug_to_aug = torch.eye(
            self.config.n_fixed_embeddings,
            self.config.n_fixed_embeddings,
            dtype=torch.bool,
            device=device,
        )
        aug_to_seq = torch.zeros(
            self.config.n_fixed_embeddings,
            seq_len,
            dtype=torch.bool,
            device=device,
        )
        seq_to_seq = torch.tril(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
        )
        seq_to_aug = torch.ones(
            seq_len,
            self.config.n_fixed_embeddings,
            dtype=torch.bool,
            device=device,
        )
        concatenated = torch.cat((
            torch.cat((aug_to_aug, aug_to_seq), dim=-1),
            torch.cat((seq_to_aug, seq_to_seq), dim=-1)
        ), dim=0)
        return concatenated

    def forward(
        self,
        batch: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_accuracy: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        base_batch_size, seq_len = batch.shape
        is_inference = targets is None
        is_training = self.training and not torch.is_inference_mode_enabled() and not is_inference
        # For inference, just return
        if is_inference:
            # The "regular" forward pass
            x = self._forward_blocks_before_head(batch)
            return self.lm_head(x)

        # Sticky batch append
        if self.has_sticky_batch[self.sticky_batch_round_robin_idx] and is_training:
            batch_with_sticky = torch.concat( (batch, self.sticky_batch[self.sticky_batch_round_robin_idx]), dim=0)
            targets_with_sticky = torch.concat( (targets, self.sticky_batch_targets[self.sticky_batch_round_robin_idx]), dim=0)
            batch_size_with_sticky = batch_with_sticky.size(0)
        else:
            batch_with_sticky = batch
            targets_with_sticky = targets
            batch_size_with_sticky = base_batch_size
        
        # The "with loss" forward pass for training
        # Construction of original + masked_variants
        valid_mask = targets != -100
        valid_mask_with_sticky = targets_with_sticky != -100
        positional_sample_weight = torch.ones(
            (batch_size_with_sticky * self.config.mask_variants_per_sequence, seq_len),
            dtype=float,
            device=batch.device
        )
        # Not to mask the last token which will always predict the boring EOS
        positional_sample_weight[:, -1] = 0.0
        # For each batch item and variant, randomly sample a swapping index
        # (Batch * variant_index, 1) -> sampled replacement sequence pos index
        masked_seq_indexes = torch.multinomial(
            positional_sample_weight.float(),
            num_samples=1, 
            replacement=self.config.mask_variants_per_sequence >= seq_len - 1
        )
        masked_variants_batch_indices = torch.arange(batch_size_with_sticky * self.config.mask_variants_per_sequence, device=batch.device)
        repeated_batch = batch_with_sticky.repeat(self.config.mask_variants_per_sequence, 1)
        masked_batch = repeated_batch.clone()
        masked_batch[masked_variants_batch_indices, masked_seq_indexes.squeeze()] = self.config.vocab_size
        batch_aug = torch.concat( (batch_with_sticky, masked_batch) )
        # Forward call
        x_aug: torch.Tensor = self._forward_blocks_before_head(batch_aug)
        x_unmasked = x_aug[:batch_size_with_sticky, :, :]
        x_masked = x_aug[batch_size_with_sticky:, :, :]

        # Gather accuracy metrics and compute the masked loss factors
        with torch.no_grad():
            # Targets for the recovery & next pred
            seq_positions = torch.arange(seq_len, device=batch.device)
            after_fault_mask = seq_positions >= masked_seq_indexes
            swapped_original_tokens = torch.gather(
                repeated_batch, dim=1, index=masked_seq_indexes)  # (B * n_variants, 1)
            masked_pred_targets = targets_with_sticky.repeat(self.config.mask_variants_per_sequence, 1)

            # Next prediction relative weights
            seq_positions = torch.arange(seq_len, device=batch.device).unsqueeze(0)
            original_pred_logits = self.lm_head(x_unmasked)  # (Batch, Seq_len, Vocab_size)
            mask_pred_logits = self.masked_pred_head(x_masked) # (Batch * n_variants, Seq_len, Vocab_size)
            original_pred_probs = torch.softmax(original_pred_logits, dim=-1)
            mask_pred_prob = torch.softmax(mask_pred_logits, dim=-1)
            accuracy = original_pred_logits[:base_batch_size, :, :].argmax(dim=-1) == targets
            accuracy.masked_fill_(~valid_mask, False) # This returned for monitoring
            safe_targets = targets_with_sticky.clamp(min=0) # Prevent neg mask crash gather
            original_target_probs = torch.gather(
                original_pred_probs, dim=-1, index=safe_targets.unsqueeze(-1)
            ).squeeze(-1) # (B, T)
            masked_target_prob = torch.gather(
                mask_pred_prob, 
                dim=-1, 
                index=safe_targets.repeat(self.config.mask_variants_per_sequence, 1).unsqueeze(-1)
            ).squeeze(-1) # (B * n_variants, T)
            sampled_mask_original_probs = original_target_probs.repeat(self.config.mask_variants_per_sequence, 1)[
                masked_variants_batch_indices % batch_size_with_sticky, masked_seq_indexes.squeeze()
            ].unsqueeze(-1) # (B * n_variants, 1)

            # Original batch weight
            original_batch_loss_wt = torch.ones(
                (batch_size_with_sticky, seq_len), 
                dtype=torch.float32, 
                device=batch.device
            )
            # Masked batch weight
            masked_pred_prob_diff = (original_target_probs.repeat(self.config.mask_variants_per_sequence, 1) - masked_target_prob).float()
            masked_pred_prob_wrong = (1 - masked_target_prob).float()
            masked_batch_loss_wt = (
                masked_pred_prob_diff.clamp(min=1e-9) + masked_pred_prob_wrong
            ).clamp(min=self.config.masked_inference_loss_flat_factor)
            masked_batch_loss_wt *= self.config.masked_inference_loss_flex_factor
            # (V+1, B, T)
            original_batch_loss_wt /= original_batch_loss_wt.sum()
            masked_batch_loss_wt /= masked_batch_loss_wt.sum()
            # TODO: delete?
            # concat_loss_wt = torch.concat( 
            #     (original_batch_loss_wt, masked_batch_loss_wt),
            #     dim=0
            # ).masked_fill_(
            #     ~(valid_mask_with_sticky).repeat(self.config.mask_variants_per_sequence + 1, 1), 
            #     0
            # ).view(-1, sticky_batch_size, seq_len)
            # # per_token_wt_sum = concat_loss_wt.sum(dim=0, keepdim=True)
            # # concat_loss_wt /= per_token_wt_sum
            # concat_loss_wt /= concat_loss_wt.sum()
            # original_batch_loss_wt = concat_loss_wt[:1, :, :].view(-1, seq_len)
            # masked_batch_loss_wt = concat_loss_wt[1:, :, :].view(-1, seq_len)
            
        loss_norm = 0
        # Raw batch for train & eval - CE loss for token ID
        loss = self.cross_entropy_loss(
            x_unmasked, 
            self.lm_head, 
            targets_with_sticky,
            # item_weight=original_batch_loss_wt,
            # item_weight_nonorm=False
        )
        loss_norm += 1
        if is_training and self.config.mask_variants_per_sequence > 0:
            # Masked batch for training only - CE loss for masked prediction
            # # TODO - what if only masked loss?
            # loss = loss + self.config.mask_variants_per_sequence * (
            #     self.cross_entropy_loss(
            #         x_masked, 
            #         self.masked_pred_head, 
            #         masked_pred_targets,
            #         # item_weight=masked_batch_loss_wt,
            #         # item_weight_nonorm=False
            #     )
            # )
            # loss_norm += self.config.mask_variants_per_sequence
            loss = self.config.mask_variants_per_sequence * (
                self.cross_entropy_loss(
                    x_masked, 
                    self.masked_pred_head, 
                    masked_pred_targets,
                    # item_weight=masked_batch_loss_wt,
                    # item_weight_nonorm=False
                )
            )
            loss_norm = self.config.mask_variants_per_sequence
        loss /= loss_norm

        # import random
        # if random.randint(0, 50) == 1:
        #     if self.has_sticky_batch[self.sticky_batch_round_robin_idx]:
        #         print("sticky pool size", self.sticky_batch[self.sticky_batch_round_robin_idx].shape, self.sticky_batch[0])
        #     print("batch (with sticky)", batch_with_sticky.shape, batch_with_sticky[0])
        #     print("masked sub-batch", masked_batch.shape, masked_batch[0])
        #     print("tgt (with sticky)", targets_with_sticky.shape, targets_with_sticky[0])
        #     # print("replaced tgt", masked_pred_targets.shape, masked_pred_targets[0])
        #     print("original_target_probs", original_target_probs.shape, original_target_probs[0])
        #     print("masked_target_prob", masked_target_prob.shape, masked_target_prob[0])
        #     print("masked_pred_prob_diff", masked_pred_prob_diff.shape, masked_pred_prob_diff[0])
        #     print("original batch pred weight", original_batch_loss_wt[0])
        #     print("replaced masked pred weight", masked_batch_loss_wt[0])

        if is_training and self.config.sticky_batch_size_batch_ratio > 0.0:
            with torch.no_grad():
                rounded_sticky_size = int(round(
                    base_batch_size * self.config.sticky_batch_size_batch_ratio))
                # Compute each item's prediction prob
                # (P, T) for seq/tgt, (P,) for prob where P may < pool limit during start
                self.sticky_batch[self.sticky_batch_round_robin_idx] = batch
                self.sticky_batch_targets[self.sticky_batch_round_robin_idx] = targets
                if self.sticky_batch[self.sticky_batch_round_robin_idx].size(0) > rounded_sticky_size:
                    last_original_batch_probs = original_target_probs[:base_batch_size, :]
                    last_original_batch_probs = last_original_batch_probs.masked_fill_(~valid_mask, 1.0)
                    last_original_batch_probs = torch.log( last_original_batch_probs.clamp(min=1e-9) )
                    last_original_batch_probs = last_original_batch_probs.sum(dim=-1)
                    sticky_batch_sample_wts_pre_exp = -last_original_batch_probs
                    sticky_batch_sample_wts = torch.exp(
                        sticky_batch_sample_wts_pre_exp
                        - sticky_batch_sample_wts_pre_exp.max()
                    )
                    # Sample by inverse normalized prob
                    last_full_batch_probs_least_indexes = torch.multinomial(
                        sticky_batch_sample_wts,
                        num_samples=rounded_sticky_size,
                    )
                    self.sticky_batch[self.sticky_batch_round_robin_idx] = (
                        self.sticky_batch
                            [self.sticky_batch_round_robin_idx]
                            [last_full_batch_probs_least_indexes, :]
                    )
                    self.sticky_batch_targets[self.sticky_batch_round_robin_idx] = (
                        self.sticky_batch_targets
                            [self.sticky_batch_round_robin_idx]
                            [last_full_batch_probs_least_indexes, :]
                    )
                self.has_sticky_batch[self.sticky_batch_round_robin_idx] = True
                self.sticky_batch_round_robin_idx = (
                    (self.sticky_batch_round_robin_idx + 1) 
                    % self.config.sticky_batch_round_robin_versions
                )

        if return_accuracy:
            return loss, accuracy
        return loss

    def _forward_blocks_before_head(self, batch):
        # Factored out to handle all calculations starting from token ID
        # Does not handle the text heads / pred heads
        batch_size, seq_len = batch.shape
        if seq_len > self.config.block_size:
            raise ValueError(
                f"Cannot forward sequence of length {seq_len}, "
                f"block size is only {self.config.block_size}"
            )

        x = self.token_embedding(batch)
        emb_positions = torch.arange(
            self.config.n_fixed_embeddings + seq_len, 
            device=batch.device
        )
        # RoPE, masking and args preparation
        rope = self.rotary_embedding(emb_positions)
        feature_mask = self._feature_selection_mask(seq_len, batch.device)
        inference_mask = self._inference_mask(seq_len, batch.device)

        kwargs_encode = {
            "mask": feature_mask,
            "rope": rope
        }
        kwargs_inference = {
            "mask": inference_mask,
        }
        kwargs_decode = {
            "mask": inference_mask,
        }
        if self.config.rope_enabled_for_inference:
            kwargs_inference["rope"] = rope
            kwargs_decode["rope"] = rope
        else:
            kwargs_inference["rope"] = None
            kwargs_decode["rope"] = None
        if self.config.recurrent_fixed_features:
            kwargs_encode["fixed_features"] = self.fixed_features_encode
            kwargs_inference["fixed_features"] = self.fixed_features_inference
            kwargs_decode["fixed_features"] = self.fixed_features_decode
        else:
            kwargs_encode["fixed_features"] = None
            kwargs_inference["fixed_features"] = None
            kwargs_decode["fixed_features"] = None
            
        for block in self.transformer.feature_selection:
            x = block(
                x,
                **kwargs_encode
            )
        for block in self.transformer.inference:
            x = block(
                x,
                **kwargs_inference
            )
        for block in self.transformer.decode:
            x = block(
                x,
                **kwargs_decode
            )

        x = self.transformer.norm(x)

        return x


class SampleGradAugmentedModel(ModelBase):
    def __init__(self, config: SampGradAugGPTConfig):
        super().__init__()
        self.config = config
        self.model = SampleGradAugmentedTransformer(config).to(dtype=config.dtype)
        self._pair_accuracy_counts = None
        self._pair_accuracy_correct = None
        self.optimizer_muon: Optional[torch.optim.Optimizer] = None
        self.optimizer_adamw: Optional[torch.optim.Optimizer] = None

    def setup_fabric(self, fabric: L.Fabric):
        self.fabric = fabric
        if not is_wrapped(self.model):
            self.model = fabric.setup_module(self.model)
            self.fabric.print(self.model)
            self.fabric.print(f"Total number of parameters: {self.get_num_params():,}")
        if self.optimizer_muon is not None and not is_wrapped(self.optimizer_muon):
            if self.optimizer_adamw is None:
                raise RuntimeError("AdamW optimizer was not initialized")
            self.optimizer_muon, self.optimizer_adamw = fabric.setup_optimizers(
                self.optimizer_muon, self.optimizer_adamw
            )
        elif self.optimizer_adamw is not None and not is_wrapped(self.optimizer_adamw):
            self.optimizer_adamw = fabric.setup_optimizers(self.optimizer_adamw)
        if self.optimizer_muon is not None and self.optimizer_adamw is not None:
            self.optimizer = self.optimizer_muon
        else:
            self.optimizer = self.optimizer_adamw

    def compute_loss(
        self,
        batch: torch.Tensor,
        backpropagate: bool,
        no_sync: bool = False,
        loss_div: int = 1,
        **_kwargs,
    ) -> torch.Tensor:
        self._assert_fabric_is_setup()
        del _kwargs
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        # Based on experiment, masking out prediction on prefix helps convergence on the entropy-free targets
        # Unlike raw GPT, it does not need to augment gradient on the exposition
        # if not 0 <= self.config.context_length < targets.size(1):
        #     raise ValueError(
        #         f"context_length must be in [0, {targets.size(1) - 1}], "
        #         f"got {self.config.context_length}"
        #     )
        # target_positions = torch.arange(targets.size(1), device=targets.device)
        # targets = targets.masked_fill(
        #     (target_positions < self.config.context_length).unsqueeze(0), -100
        # )

        if backpropagate and self._pair_accuracy_counts is None:
            self._pair_accuracy_counts = torch.zeros(
                self.config.block_size, dtype=torch.long, device=batch.device
            )
            self._pair_accuracy_correct = torch.zeros_like(
                self._pair_accuracy_counts
            )

        is_fsdp = isinstance(self.model.module, FSDPModule)
        with self.fabric.no_backward_sync(self.model, no_sync and not is_fsdp):
            if backpropagate:
                loss, accuracy = self.model(
                    inputs, targets=targets, return_accuracy=True
                )
                self._record_pair_accuracy(accuracy, targets)
            else:
                loss = self.model(inputs, targets=targets)
            loss = loss / loss_div
            if backpropagate:
                self.fabric.backward(loss)
        return loss.detach()

    def _record_pair_accuracy(
        self, accuracy: torch.Tensor, targets: torch.Tensor
    ):
        seq_len = targets.size(1)
        self._pair_accuracy_counts[:seq_len].add_((targets != -100).sum(dim=0))
        self._pair_accuracy_correct[:seq_len].add_(accuracy.sum(dim=0))

    def get_custom_metrics(self) -> Dict[str, Any]:
        if self._pair_accuracy_counts is None:
            return {}
        stats = torch.stack(
            [self._pair_accuracy_counts, self._pair_accuracy_correct]
        )
        if self.fabric.world_size > 1:
            stats = self.fabric.all_reduce(stats, reduce_op="sum")
        counts, correct = stats
        observed = torch.nonzero(counts, as_tuple=False).flatten()
        if observed.numel():
            per_position = correct[observed].float() / counts[observed]
            indices = observed.cpu().tolist()
            values = per_position.cpu().tolist()
            metrics = {
                "pair_accuracy_next": per_position.mean().item(),
                "pair_accuracy_prev": None,
                "pair_accuracy_by_index": {
                    f"{index},-1": {"next": accuracy, "prev": None}
                    for index, accuracy in zip(indices, values)
                },
            }
        else:
            metrics = {
                "pair_accuracy_next": None,
                "pair_accuracy_prev": None,
                "pair_accuracy_by_index": {},
            }
        self._pair_accuracy_counts.zero_()
        self._pair_accuracy_correct.zero_()
        return metrics

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: Tuple[float, float],
        use_fused: Optional[bool] = None,
        use_muon: bool = False,
        muon_momentum: float = 0.95,
    ):
        muon_class = getattr(torch.optim, "Muon", None) if use_muon else None
        if use_muon and muon_class is None:
            raise RuntimeError(
                "Normalized Transformer requires torch.optim.Muon, available in PyTorch 2.9 "
                "and newer."
            )

        named_parameters = [
            (name, parameter)
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        ]
        # print([name for name, _ in named_parameters])
        muon_named_parameters = (
            [
                (name, parameter)
                for name, parameter in named_parameters
                if parameter.ndim == 2
                and not name.endswith("token_embedding.weight")
                and not name.endswith("lm_head.weight")
            ]
            if use_muon
            else []
        )
        # print([name for name, _ in muon_named_parameters])
        muon_parameters = [parameter for _, parameter in muon_named_parameters]
        muon_parameter_ids = {id(parameter) for parameter in muon_parameters}
        adamw_decay = [
            parameter
            for name, parameter in named_parameters
            if parameter.ndim >= 2
            and not name.endswith("token_embedding.weight")
            and not name.endswith("lm_head.weight")
            and id(parameter) not in muon_parameter_ids
        ]
        adamw_no_decay = [
            parameter 
            for name, parameter in named_parameters
            if parameter.ndim < 2
            or name.endswith("token_embedding.weight")
            or name.endswith("lm_head.weight")
            and id(parameter) not in muon_parameter_ids
        ]
        optimizer_parameter_ids = [
            id(parameter)
            for parameter in muon_parameters + adamw_decay + adamw_no_decay
        ]
        trainable_ids = {id(parameter) for _, parameter in named_parameters}
        if (
            len(optimizer_parameter_ids) != len(set(optimizer_parameter_ids))
            or set(optimizer_parameter_ids) != trainable_ids
        ):
            raise RuntimeError(
                "Muon and AdamW parameter groups must cover every trainable "
                "parameter exactly once"
            )

        if muon_parameters:
            assert muon_class is not None
            self.optimizer_muon = muon_class(
                muon_parameters,
                lr=learning_rate,
                weight_decay=weight_decay,
                momentum=muon_momentum,
                adjust_lr_fn="match_rms_adamw",
            )
        else:
            self.optimizer_muon = None
            print("Normalized Transformer is not using Muon optimizer.")
        self.optimizer_adamw = torch.optim.AdamW(
            [
                {"params": adamw_decay, "weight_decay": weight_decay},
                {"params": adamw_no_decay, "weight_decay": 0.0},
            ],
            lr=learning_rate,
            betas=betas,
            eps=1e-8,
            fused=use_fused,
        )
        self.optimizer = self.optimizer_muon if self.optimizer_muon is not None else self.optimizer_adamw

    def optimizer_step(
        self,
        learning_rate: Optional[float] = None,  # If given, use this learning rate
        grad_clip: Optional[float] = None,  # If given, clip gradient norm
    ) -> Optional[torch.Tensor]:
        """
        Performs a single optimization step.
        If gradient clipping is enabled, return the gradient norm before clipping.
        """
        self._assert_fabric_is_setup()

        # Update learning rate
        if learning_rate is not None:
            for optimizer in (self.optimizer_muon, self.optimizer_adamw):
                if optimizer is not None:
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = learning_rate

        # Clip gradient
        grad_norm = None
        if grad_clip is not None:
            group_norms = []
            for optimizer in (self.optimizer_muon, self.optimizer_adamw):
                if optimizer is not None:
                    model_grad_norm = self.fabric.clip_gradients(
                        self.model, optimizer, max_norm=grad_clip
                    )
                    group_norms.extend(
                        norm
                        for norm in (model_grad_norm,)
                        if norm is not None
                    )
            if group_norms:
                grad_norm = torch.linalg.vector_norm(torch.stack(group_norms))

        # Step optimizer
        for optimizer in (self.optimizer_muon, self.optimizer_adamw):
            if optimizer is not None:
                optimizer.step()
        for optimizer in (self.optimizer_muon, self.optimizer_adamw):
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
        self.training_steps += 1

        # Return gradient norm
        return grad_norm

    def compile(self):
        self._assert_fabric_is_setup(setup=False)
        self.model.compile()

    def train(self):
        self.model.train()

    def eval(self):
        self.model.eval()

    def get_num_params(self, non_embedding: bool = True) -> int:
        return self.model.get_num_params(non_embedding)

    def _get_checkpoint_state(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {
            "model": self.model,
            "training_steps": self.training_steps,
        }
        if self.optimizer_muon is not None and self.optimizer_adamw is not None:
            state["optimizer_muon"] = self.optimizer_muon
            state["optimizer_adamw"] = self.optimizer_adamw
        elif self.optimizer_adamw is not None:
            state["optimizer"] = self.optimizer_adamw
        return state

    def crop_block_size(self, block_size: int):
        if not 0 < block_size <= self.config.block_size:
            raise ValueError(
                f"block_size must be in [1, {self.config.block_size}], got {block_size}"
            )
        self.config.block_size = block_size
