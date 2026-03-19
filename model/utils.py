import os
rank = int(os.environ['RANK'])

from transformers import AutoTokenizer, TrainingArguments, Trainer
from datasets import load_dataset
import numpy as np
import evaluate
import torch
import math
import lm_eval
from lm_eval.models.huggingface import HFLM
import torch.nn.functional as F
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

device_count = max(1, torch.cuda.device_count())


class ScheduledTrainer(Trainer):
    def create_scheduler(self, num_training_steps, optimizer):
        warmup = self.args.get_warmup_steps(num_training_steps)
        decay =  num_training_steps - warmup
        min_lr = 0.05
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer if optimizer is None else optimizer,
            lambda step: step / warmup if step < warmup else ((math.cos(min(1, (step - warmup) / decay) * math.pi) + 1) / 2 * (1 - min_lr) + min_lr)
        )
        self._created_lr_scheduler = True
        return self.lr_scheduler
    
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        try:
            if rank > 0:
                return
            eval_model = HFLM(pretrained=self.model, tokenizer=self.eval_tokenizer, device=self.model.device)
            results = lm_eval.simple_evaluate(
                model=eval_model,
                tasks=['lambada_openai'],
                task_manager=lm_eval.tasks.TaskManager(),
                num_fewshot=0,
                batch_size=1,
                limit=0.1
            )
            metrics = {}
            for task, task_results in results['results'].items():
                try:
                    if 'acc,none' in task_results:
                        metrics[f"{task}"] = task_results['acc,none']
                    elif 'acc' in task_results:
                        metrics[f"{task}"] = task_results['acc']
                except:
                    pass
            self.log(metrics)
            return metrics
        except:
            return


def data_collator(features):
    input_ids = [feature['input_ids'][:4096] for feature in features]
    return {'input_ids': torch.as_tensor(input_ids)}

def trainLM(
    model, output_dir, log_name, train_dataset, train_steps,
    batch_size=64, accum=1, lr=5e-4, weight_decay=0.1, scheduler=None, optimizer=(None, None), data_collator=data_collator,
    warmup_ratio=0.05, resume=False, tokenizer=None,
    log_steps=10, save_steps=1, save_total_limit=20, eval_steps=1, bf16=True,
):
    training_args = TrainingArguments(
        output_dir=output_dir + "/" + log_name,
        logging_dir=output_dir + "/runs/" + log_name,
        learning_rate=lr,
        weight_decay=weight_decay,
        lr_scheduler_kwargs=scheduler,
        warmup_ratio=warmup_ratio,
        max_steps=train_steps,
        logging_steps=log_steps,
        logging_first_step=True,
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        eval_strategy="steps",
        eval_steps=eval_steps,
        per_device_train_batch_size=batch_size // device_count,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=accum,
        max_grad_norm=1.0,
        report_to="tensorboard",
        bf16=bf16
    )

    trainer = ScheduledTrainer(
        model=model,
        args=training_args,
        optimizers=optimizer,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset={'x': []}
    )
    trainer.eval_tokenizer = tokenizer
    trainer.train(resume_from_checkpoint=resume)