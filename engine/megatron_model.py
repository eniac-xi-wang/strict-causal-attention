"""Megatron Core GPT for the two packed-document pretraining arms (TP=PP=1)."""
import hashlib
from functools import partial

import torch
from torch.nn import functional as F
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_config import TransformerConfig
from model import HeadRMSNorm


class StrictSelfAttention(SelfAttention):
    def forward(self, *args, **kwargs):
        output, bias = super().forward(*args, **kwargs)
        # Megatron normally adds the output bias later, in the residual block.
        if bias is not None:
            output = output + bias
        return torch.cat((output[:1] * 0, output[1:]), dim=0), None


class PackedMegatronGPT(GPTModel):
    def __init__(self, settings, variant, precision=torch.bfloat16):
        if variant not in ('vanilla', 'diagonal_free'):
            raise ValueError(variant)
        cfg = TransformerConfig(
            num_layers=settings['n_layers'], hidden_size=settings['hidden_size'],
            num_attention_heads=settings['n_heads'], ffn_hidden_size=settings['intermediate_size'],
            layernorm_epsilon=settings['layer_norm_epsilon'], init_method_std=settings['init_std'],
            bf16=precision == torch.bfloat16, params_dtype=precision, pipeline_dtype=precision,
            hidden_dropout=0., attention_dropout=0., activation_func=partial(F.gelu, approximate='tanh'),
            bias_activation_fusion=False, bias_dropout_fusion=False, masked_softmax_fusion=False,
            attention_softmax_in_fp32=True, apply_query_key_layer_scaling=False,
            qk_layernorm='qk_norm_eps' in settings,
            attention_backend=AttnBackend.local, use_cpu_initialization=True, persist_layer_norm=False,
            perform_initialization=False, calculate_per_token_loss=True)
        spec = get_gpt_layer_local_spec()
        if variant == 'diagonal_free':
            spec.submodules.self_attention.module = StrictSelfAttention
        super().__init__(config=cfg, transformer_layer_spec=spec, vocab_size=settings['vocab_size'],
                         max_sequence_length=settings['context_length'], position_embedding_type='learned_absolute',
                         share_embeddings_and_output_weights=True)
        self.variant = variant
        mask = torch.ones(settings['context_length'], settings['context_length'], dtype=torch.bool)
        mask.triu_(0 if variant == 'diagonal_free' else 1)
        mask[0, 0] = False
        self.register_buffer('blocked', mask, persistent=False)
        # The local backend's default fill is -10000. Archived logits exceed this
        # scale. Both arms require zero probability on forbidden keys at any scale.
        for layer in self.decoder.layers:
            layer.self_attention.core_attention.scale_mask_softmax.mask_func = hard_mask
            if cfg.qk_layernorm:
                attn = layer.self_attention
                attn.q_layernorm = HeadRMSNorm(cfg.kv_channels, settings['qk_norm_eps'])
                attn.k_layernorm = HeadRMSNorm(cfg.kv_channels, settings['qk_norm_eps'])

    def forward(self, ids, labels=None):
        length = ids.size(1)
        positions = torch.arange(length, device=ids.device).expand_as(ids)
        return super().forward(ids, positions, self.blocked[:length, :length][None, None], labels=labels)


def hard_mask(scores, blocked):
    return scores.masked_fill_(blocked, -torch.inf)


def mapped_weights(source, target):
    """Map QKV from [q/k/v, head, channel] to Megatron's [head, q/k/v, channel]."""
    modules = [(source.embedding, target.embedding.word_embeddings),
               (source.position, target.embedding.position_embeddings),
               (source.final_norm, target.decoder.final_layernorm)]
    for a, b in zip(source.blocks, target.decoder.layers):
        if getattr(a.attn, 'q_norm', None) is not None:
            modules.extend([(a.attn.q_norm,b.self_attention.q_layernorm), (a.attn.k_norm,b.self_attention.k_layernorm)])
        modules.extend([(a.ln1, b.input_layernorm), (a.attn.out, b.self_attention.linear_proj),
                        (a.ln2, b.pre_mlp_layernorm), (a.fc, b.mlp.linear_fc1), (a.proj, b.mlp.linear_fc2)])
        for name, param in a.attn.qkv.named_parameters():
            reordered = param.reshape(3, a.attn.n_heads, -1, *param.shape[1:]).transpose(0, 1).reshape_as(param)
            yield getattr(b.self_attention.linear_qkv, name), reordered.detach()
    for old, new in modules:
        for name, param in old.named_parameters(recurse=False):
            yield getattr(new, name), param.detach()


@torch.no_grad()
def initialize_from(source, model):
    originals = {param: value for param, value in mapped_weights(source, model)}
    if set(originals) != set(model.parameters()) or model.shared_embedding_or_output_weight() is not model.embedding.word_embeddings.weight:
        raise ValueError('Incomplete GPT mapping or untied embeddings')
    for param, value in originals.items():
        param.copy_(value)
    return originals


def weight_digest(model):
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        digest.update(name.encode())
        digest.update(param.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()
