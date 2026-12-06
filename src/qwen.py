"""Loading Qwen on the Mac exactly as it was run for the evaluation.

Two copies are needed, because the base model and the fine-tune were evaluated in different setups:

- Notebook 04 ran the base model with 16-bit (bfloat16) weights on the Mac.
- Notebook 05c trained and ran the fine-tune (on the teacher's labels) on Colab with the base weights
  stored in 4 bits (NF4). The adapter learned its corrections on top of those rounded weights, so on the
  unrounded model it gives a different answer on 31 of the 300 test posts (notebook 07).

The Mac can't run the 4-bit format Colab used (bitsandbytes needs an NVIDIA GPU), so round_to_4bit rounds
the weights to the same 4-bit values and keeps them as 16-bit numbers. With that, the Mac gives the same
answer as Colab on all 300 test posts (notebook 07).
"""

from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from src.prompts import use_greedy_decoding

QWEN = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = Path(__file__).resolve().parents[1] / "models.nosync" / "lora_adapter_teacher"  # notebook 05c
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"  # MPS is the Apple Silicon GPU

# The 16 values of NF4 ("4-bit NormalFloat"), the format bitsandbytes used on Colab. They are spaced
# so that normally distributed weights use each value about equally often.
NF4_VALUES = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
])


def round_to_4bit(model):
    """Round the weights of every linear layer to NF4, the way bitsandbytes stored them on Colab.

    The weights are rounded in blocks of 64. Each block is divided by its largest absolute weight, so it
    lies between -1 and 1, then each weight snaps to the nearest NF4 value and is scaled back. (Colab also
    compressed those scales, which this skips; it changes almost nothing.)
    """
    midpoints = (NF4_VALUES[1:] + NF4_VALUES[:-1]) / 2  # a weight above a midpoint rounds to the next value up
    for layer in model.model.layers:  # the transformer blocks; the embeddings stayed 16-bit on Colab too
        for module in layer.modules():
            if isinstance(module, torch.nn.Linear):
                weight = module.weight.data
                blocks = weight.float().reshape(-1, 64)
                scales = blocks.abs().max(dim=1, keepdim=True).values
                nearest = torch.bucketize(blocks / scales, midpoints)  # index of the nearest NF4 value
                module.weight.data = (NF4_VALUES[nearest] * scales).reshape(weight.shape).to(weight.dtype)


def load_base_model():
    """The base model as notebook 04 ran it: 16-bit (bfloat16) weights on the Mac's GPU, greedy decoding."""
    model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.bfloat16).to(DEVICE)
    model.eval()  # inference only, no training
    use_greedy_decoding(model)
    return model


def load_finetuned_model():
    """The fine-tune as notebook 05c ran it: base weights rounded to 4 bits, float16 math, LoRA adapter on top.

    Inside a `with model.disable_adapter():` block, the same model answers without the adapter.
    """
    model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float16)  # Colab computed in float16
    round_to_4bit(model)
    model = PeftModel.from_pretrained(model.to(DEVICE), ADAPTER_DIR)
    model.eval()
    use_greedy_decoding(model)
    return model
