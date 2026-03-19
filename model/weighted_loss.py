import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutput, CausalLMOutputWithPast
from fla.models.utils import Cache

from .model import NextLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3Model


class Qwen3DecoderLayerWithAttnOutput(Qwen3DecoderLayer):
    def forward(
        self,
        hidden_states,
        attention_mask = None,
        position_ids = None,
        past_key_value = None,
        output_attentions = False,
        use_cache = False,
        cache_position = None,
        position_embeddings = None,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states, self_attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        attn_outputs = hidden_states
        hidden_states = residual + hidden_states
        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        B, H, T, _ = self_attn_weights.size()
        seq = torch.arange(T, device=self_attn_weights.device)
        distance = F.relu(seq.view(T, 1) - seq.view(1, T) - 3).unsqueeze(0).unsqueeze(0).bfloat16()
        
        self_attn_weights[:, :, :, 0] = 0
        score = self_attn_weights * self_attn_weights.ge(0.2)
        score = (score * distance).sum(-1)
        score = (score.sum(dim=1) / 4096).to(hidden_states.dtype)
        outputs = (hidden_states, score)
        return outputs

class Qwen3ModelWithAttnOutput(Qwen3Model):
    def __init__(self, config):
        super().__init__(config)
        for i in range(config.num_hidden_layers):
            layer = Qwen3DecoderLayerWithAttnOutput(config, i)
            layer.self_attn = self.layers[i].self_attn
            layer.mlp = self.layers[i].mlp
            layer.input_layernorm = self.layers[i].input_layernorm
            layer.post_attention_layernorm = self.layers[i].post_attention_layernorm
            self.layers[i] = layer


class NextLMWeightedLoss(NextLM):
    def __init__(self, config, ref):
        super().__init__(config)
        self.ref = ref
    
    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=None, return_dict=None):
        if not self.training:
            if use_cache and not isinstance(past_key_values, Cache):
                past_key_values = Cache.from_legacy_cache(past_key_values)
            with torch.no_grad():
                h = self.emb(input_ids)
                for layer in self.layer:
                    h, past_key_values = layer(h, past_key_values, use_cache)
                logits = self.lm_head(self.norm(h))
            return CausalLMOutputWithPast(
                logits=logits,
                past_key_values=past_key_values
            )
        
        num_layers = len(self.layer)
        self.ref.eval()
        with torch.no_grad():
            ref = self.ref(input_ids=input_ids, attention_mask=attention_mask)
            attentions = ref['attentions']
            for i in range(1, num_layers):
                attentions[0].add_(attentions[i])
            weights = (attentions[0] + 1).log()
        
        h = self.emb(input_ids)
        for layer in self.layer:
            h, _ = layer(h)
        logits = self.lm_head(self.norm(h))

        shift_logits = logits[:, :-1].contiguous()
        logits = shift_logits.view(-1, logits.size(-1))
        weights = weights[:, :-1].contiguous().view(-1)
        labels = input_ids[:, 1:].contiguous().view(-1)

        loss = (F.cross_entropy(logits, labels, reduction="none") * weights).mean()

        return {
            "loss": loss
        }