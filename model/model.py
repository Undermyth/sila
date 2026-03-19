import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.generation.utils import GenerationMixin
from transformers.modeling_outputs import CausalLMOutput, CausalLMOutputWithPast

from fla.modules import ShortConvolution, FusedRMSNormGated
from fla.models.utils import Cache

from .kernel import general_mdp_triton


class NextLMConfig(PretrainedConfig):
    model_type = "nextlm"
    def __init__(
        self,
        hidden_size = 1024,
        vocab_size = 151936,
        num_hidden_layers = 28,
        mlp_size = 3072,
        num_heads = 16,
        conv_size = 4,
        conv_act = 'silu',
        init_std = 0.02,
        **kwargs,
    ):
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_hidden_layers = num_hidden_layers
        self.mlp_size = mlp_size
        self.num_heads = num_heads
        self.conv_size = conv_size
        self.conv_act = conv_act
        self.init_std = init_std
        super().__init__(**kwargs)


class WorkingMemory(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        
        self.query = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.key = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.value = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.out = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        
        self.num_heads = config.num_heads
        self.head_size = config.hidden_size // config.num_heads
        self.use_conv = (config.conv_size > 1)

        if self.use_conv:
            self.q_conv = ShortConvolution(config.hidden_size, config.conv_size, activation=config.conv_act)
            self.k_conv = ShortConvolution(config.hidden_size, config.conv_size, activation=config.conv_act)
            self.v_conv = ShortConvolution(config.hidden_size, config.conv_size, activation=config.conv_act)

        self.w_lr = nn.Linear(self.head_size, config.num_heads, bias=False)
        self.w_dc = nn.Linear(self.head_size, config.num_heads, bias=False)
        self.wx_lr = nn.Linear(config.hidden_size, config.num_heads)
        self.wx_dc = nn.Linear(config.hidden_size, config.num_heads)
        self.w_mix = nn.Linear(config.hidden_size, config.num_heads)
        
        nn.init.uniform_(self.wx_lr.bias, -1., 1.)
        nn.init.constant_(self.wx_dc.bias, 0.5)
        nn.init.constant_(self.w_mix.bias, 0.)
        
        self.mem_init = nn.Parameter(torch.zeros((config.num_heads, self.head_size, self.head_size)))
        nn.init.normal_(self.mem_init, std=0.01)

        self.g_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.o_norm = FusedRMSNormGated(self.head_size, eps=1e-6)
        
    def forward(self, x, past_key_values=None, use_cache=False):
        B, T, _ = x.size()
        H = self.num_heads
        d = self.head_size
        
        last_state = None
        if past_key_values is not None and len(past_key_values) > self.layer_idx:
            last_state = past_key_values[self.layer_idx]
        
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        if self.use_conv:
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            if last_state is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state['conv_state']
            q, conv_state_q = self.q_conv(x=q, cache=conv_state_q, output_final_state=use_cache)
            k, conv_state_k = self.k_conv(x=k, cache=conv_state_k, output_final_state=use_cache)
            v, conv_state_v = self.v_conv(x=v, cache=conv_state_v, output_final_state=use_cache)
        q = q.view(B, T, H, -1)
        k = k.view(B, T, H, -1)
        v = v.view(B, T, H, -1)
        
        lr_m = k.float()
        dc_m = lr_m
        b_lr = self.wx_lr(x).float()
        b_dc = self.wx_dc(x).float()

        k = F.normalize(k, dim=-1).to(k.dtype)
        m = last_state['recurrent_state'] if last_state is not None else torch.tile(self.mem_init.unsqueeze(0), (B, 1, 1, 1)).float()
        o = torch.empty_like(v)
        a = k
        b = k
        
        o, m = general_mdp_triton(
            q.float(), k, v, a, b, lr_m, dc_m, self.w_lr.weight, b_lr, self.w_dc.weight, b_dc, m, o, B, T, H, d,
            recall_first=True, output_final_state=use_cache
        )
        
        if past_key_values is not None:
            past_key_values.update(
                recurrent_state=m,
                conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_conv else None,
                layer_idx=self.layer_idx,
                offset=T
            )
        mix = torch.sigmoid(self.w_mix(x)).view(B, T, H, -1)
        diag_v = (q * k).sum(-1, keepdim=True) * mix * v

        g = self.g_proj(x).view(B, T, H, -1)
        o = self.o_norm(o + diag_v, g)
        o = o.view(B, T, -1).to(x.dtype)
        o = self.out(o)
        return o, past_key_values


class GatedMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.mlp_size, bias=False)
        self.up = nn.Linear(config.hidden_size, config.mlp_size, bias=False)
        self.down = nn.Linear(config.mlp_size, config.hidden_size, bias=False)
        
    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class NextLMBlock(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.wm = WorkingMemory(config, layer_idx)
        self.mlp = GatedMLP(config)
        self.norm1 = nn.RMSNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.RMSNorm(config.hidden_size, eps=1e-6)
        
    def forward(self, x, past_key_values=None, use_cache=False):
        m, past_key_values = self.wm(self.norm1(x), past_key_values, use_cache)
        x = x + m
        f = self.mlp(self.norm2(x))
        x = x + f
        return x, past_key_values

class NextLM(PreTrainedModel, GenerationMixin):
    config_class = NextLMConfig
    _tied_weights_keys = ["lm_head.weight"]
    _supports_cache_class = True
    _skip_keys_device_placement = ["past_key_values"]
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.layer = nn.ModuleList([NextLMBlock(config, i) for i in range(config.num_hidden_layers)])
        self.emb = nn.Embedding(config.vocab_size, config.hidden_size)
        nn.init.normal_(self.emb.weight, std=config.init_std)
        self.norm = nn.RMSNorm(config.hidden_size, eps=1e-6)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight
    
    def prepare_inputs_for_generation(
        self,
        input_ids = None,
        past_key_values = None,
        use_cache = True,
        **kwargs
    ):
        if past_key_values is not None and len(past_key_values) > 0:
            input_ids = input_ids[:, -1:]
        model_inputs = {
            'input_ids': input_ids.contiguous(),
            'past_key_values': past_key_values,
            'use_cache': use_cache,
        }
        return model_inputs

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
        
        h = self.emb(input_ids)
        for layer in self.layer:
            h, _ = layer(h)
        logits = self.lm_head(self.norm(h))
        
        shift_logits = logits[:, :-1].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, logits.size(-1)), shift_labels.view(-1))
        
        return {
            "loss": loss
        }
    
    def get_input_embeddings(self):
        return self.emb

    def set_input_embeddings(self, value):
        self.emb = value

    def get_output_embeddings(self):
        return self.lm_head
    
    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.layer = decoder

    def get_decoder(self):
        return self.layer