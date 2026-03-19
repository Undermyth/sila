import torch
import transformers
from transformers import AutoTokenizer
from datasets import load_from_disk
from model.utils import trainLM
from model.model import NextLMConfig
from model.weighted_loss import NextLMWeightedLoss, Qwen3ModelWithAttnOutput

ref = Qwen3ModelWithAttnOutput.from_pretrained(
    "Qwen/Qwen3-0.6B-Base",
    use_sliding_window=False,
    use_cache=False,
    output_attentions=True,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager"
)
config = NextLMConfig(
    hidden_size = 1024,
    vocab_size = 151936,
    num_hidden_layers = 28,
    mlp_size = 3072,
    num_heads = 16,
)

batch_size = 80
accum = 1
total_batch = batch_size * accum

transformers.set_seed(42)

model = NextLMWeightedLoss(config, ref)

train_dataset = load_from_disk('datasets/fineweb-edu-15BT-4096')
total_steps = len(train_dataset) // total_batch
trainLM(
    model, "results", "NextLM-0.6B",
    train_dataset, total_steps,
    batch_size=batch_size, warmup_ratio=0.05, lr=1e-4, weight_decay=0.1, accum=accum,
    log_steps=100, save_steps=5000, eval_steps=5000, bf16=True,
    tokenizer=AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
)