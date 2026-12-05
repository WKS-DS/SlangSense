"""QLoRA training for Qwen2.5-1.5B-Instruct, used by notebook 05c.

The code and settings are notebook 05's, copied here so notebook 05c trains its adapter exactly the same
way, with only the labels changed. Notebook 05 keeps its own copy as the record of the first run.

bitsandbytes (4-bit loading) needs an NVIDIA GPU, so this only runs on Colab, not on the Mac.
"""

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from src.prompts import ask_llm, build_messages, use_greedy_decoding
from src.qwen import QWEN

SEED = 42
tokenizer = AutoTokenizer.from_pretrained(QWEN)

LORA_CONFIG = LoraConfig(
    r=16,  # rank: the size of the small matrices
    lora_alpha=32,  # how strongly the adapter counts; twice the rank is a common choice
    lora_dropout=0.05,  # randomly ignore 5% of the adapter's inputs while training, against overfitting
    target_modules="all-linear",  # add an adapter to every attention and feed-forward layer
    task_type="CAUSAL_LM",  # a model that writes text one token at a time
)


def load_model():
    """A fresh copy of the base model, with its weights stored in 4 bits."""
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",  # NormalFloat4, a 4-bit format designed for model weights
        bnb_4bit_compute_dtype=torch.float16,  # the math still runs in 16 bits (the T4 has no bfloat16)
        bnb_4bit_use_double_quant=True,  # also compress the scaling numbers, saving a little more memory
    )
    return AutoModelForCausalLM.from_pretrained(
        QWEN, quantization_config=quantization, dtype=torch.float16, device_map="cuda"
    )


def to_dataset(posts):
    """Turn posts into prompt/answer pairs: the zero-shot prompt, answered with the post's label."""
    examples = []
    for text, label in zip(posts["text"], posts["label"]):
        examples.append({
            "prompt": build_messages(text),
            "completion": [{"role": "assistant", "content": label}],
        })
    return Dataset.from_list(examples)


def make_trainer(train_posts, val_posts, output_dir, epochs=1, eval_steps=None, save_steps=None, logging_steps=5):
    """One training run: a fresh 4-bit model with a new LoRA adapter, and the settings every run shares."""
    config = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=2e-4,
        warmup_steps=0.03,  # a number below 1 means a share of all steps
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        max_length=512,  # the longest training example is 368 tokens, so nothing gets cut
        logging_steps=logging_steps,  # how often to record the training loss
        eval_strategy="steps" if eval_steps else "no",
        eval_steps=eval_steps,  # how often to compute the validation loss
        eval_on_start=bool(eval_steps),  # the validation loss before any training, as a starting point
        save_strategy="steps" if save_steps else "no",
        save_steps=save_steps,
        save_total_limit=2,  # keep only the 2 newest checkpoints
        disable_tqdm=False,  # show a progress bar and loss table while training
        report_to="none",  # no online experiment tracker
        seed=SEED,
    )
    trainer = SFTTrainer(
        model=load_model(),
        args=config,
        train_dataset=to_dataset(train_posts),
        eval_dataset=to_dataset(val_posts) if eval_steps else None,
        processing_class=tokenizer,
        peft_config=LORA_CONFIG,
    )
    # trl stores the adapter in bfloat16, which the T4 doesn't support; keep it in 32-bit instead
    for param in trainer.model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    return trainer


def loss_table(trainer):
    """Training and validation loss at each logged step."""
    log = pd.DataFrame(trainer.state.log_history)
    columns = [column for column in ["loss", "eval_loss"] if column in log]
    table = log.groupby("step")[columns].first()  # a step's training and validation entries become one row
    return table.rename(columns={"loss": "train_loss", "eval_loss": "val_loss"})


def label_posts(model, texts):
    """Ask the fine-tuned model about each post, exactly as notebook 04 did. Returns the raw replies."""
    model.eval()  # switch off training-only behavior such as dropout
    use_greedy_decoding(model)
    return [ask_llm(model, tokenizer, text) for text in texts]
