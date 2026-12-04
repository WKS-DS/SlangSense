"""SlangSense live demo: paste a crypto post and see how every model reads it.

Run from the repo root:  uv run python app.py
The app opens in the browser at http://127.0.0.1:7860 and runs only on this computer.
It needs the fine-tuned adapter from notebook 05 in models.nosync/lora_adapter/ (see the README).
"""

import html
import logging
import time
from pathlib import Path

# Hide a harmless notice from torch saying a feature we don't use isn't supported on macOS
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").addFilter(lambda record: False)
import gradio as gr
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from transformers.utils import logging as transformers_logging
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.evaluate import load_preds, load_test
from src.labels import CRYPTOBERT_LABELS, FINBERT_LABELS, parse_reply, vader_label
from src.prompts import ask_llm_with_probabilities, use_greedy_decoding
from src.slang import MEANINGS, PLAIN, SLANG_RE, clean_term, find_slang, translate_slang

transformers_logging.set_verbosity_error()  # hide notices about weights the classifiers don't use
transformers_logging.disable_progress_bar()

QWEN = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = Path(__file__).resolve().parent / "models.nosync" / "lora_adapter"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"  # MPS is the Apple Silicon GPU

# The models in the verdict table, and the name of each one's stored test-set predictions in results/
MODELS = {
    "VADER": "vader",
    "FinBERT": "finbert",
    "CryptoBERT": "cryptobert",
    "Qwen, few-shot (base)": "llm_fewshot",
    "Qwen, fine-tuned (LoRA)": "llm_lora",
}

# Backup posts: test posts where the five models split three ways (found in notebook 07),
# with a note on why each one is worth showing
BACKUP_POSTS = {
    808656: "The slide 2 post. VADER counts \"funny\" and \"ready\" as positive; FinBERT shrugs.",
    1015993: "VADER reads \"lmfao\" as positive. FinBERT doesn't know \"pump and dump\".",
    378305: "VADER gets this one: \"fud\" is in its word list. The fine-tune calls it bullish.",
    1095963: "Few-shot says bearish; the fine-tune and CryptoBERT read \"moon\" correctly.",
    929343: "A question, so neutral by hand. CryptoBERT and few-shot pick a side.",
    859318: "A plain post: VADER reads \"rest in peace\" as positive; the author is warning people.",
}


# ---------------------------------------------------------------------------
# 1. Load every model once, when the app starts
# ---------------------------------------------------------------------------

if not (ADAPTER_DIR / "adapter_model.safetensors").exists():
    raise SystemExit(f"No adapter in {ADAPTER_DIR}. Copy it from Google Drive first (see the README).")

print("Loading models...")
vader = SentimentIntensityAnalyzer()
finbert = pipeline("text-classification", model="ProsusAI/finbert")
cryptobert = pipeline("text-classification", model="ElKulako/cryptobert")

tokenizer = AutoTokenizer.from_pretrained(QWEN)
base_model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.bfloat16).to(DEVICE)
# Put the LoRA adapter on top of the base model. The adapter can be switched off,
# so this one copy of Qwen is both the base model and the fine-tuned one.
qwen = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
qwen.eval()  # inference only, no training
use_greedy_decoding(qwen)


# ---------------------------------------------------------------------------
# 2. Run the models on one post
# ---------------------------------------------------------------------------

def ask_qwen(text, few_shot=False):
    """Ask Qwen about one post. Returns the label, the raw reply and the probability of each label."""
    reply, probabilities = ask_llm_with_probabilities(qwen, tokenizer, text, few_shot)
    return parse_reply(reply), reply, probabilities


def run_models(text):
    """Every model's verdict on one post, the same way each was run on the test set.

    Returns the verdicts as {model: (label, details)} and Qwen's probabilities for three setups.
    """
    compound = vader.polarity_scores(text)["compound"]
    finbert_out = finbert(text, truncation=True)[0]
    cryptobert_out = cryptobert(text, truncation=True, max_length=128)[0]  # CryptoBERT reads up to 128 tokens

    with qwen.disable_adapter():  # adapter off: the untrained base model
        fewshot_label, fewshot_reply, fewshot_probs = ask_qwen(text, few_shot=True)
        _, _, zeroshot_probs = ask_qwen(text)
    lora_label, lora_reply, lora_probs = ask_qwen(text)  # adapter back on: the fine-tuned model

    verdicts = {
        "VADER": (vader_label(compound), f"compound score {compound:+.2f}"),
        "FinBERT": (FINBERT_LABELS[finbert_out["label"]], f"{finbert_out['score']:.0%} sure"),
        "CryptoBERT": (CRYPTOBERT_LABELS[cryptobert_out["label"]], f"{cryptobert_out['score']:.0%} sure"),
        "Qwen, few-shot (base)": (fewshot_label, f'replied "{fewshot_reply}"'),
        "Qwen, fine-tuned (LoRA)": (lora_label, f'replied "{lora_reply}"'),
    }
    probabilities = {"few-shot": fewshot_probs, "adapter off": zeroshot_probs, "adapter on": lora_probs}
    return verdicts, probabilities


# ---------------------------------------------------------------------------
# 3. Turn the results into what the screen shows
# ---------------------------------------------------------------------------

def pill(label):
    """A label as a colored tag (the colors are set in CSS at the bottom of this file)."""
    return f'<span class="pill {label}">{label}</span>'


def html_table(headers, rows, shaded=()):
    """A simple HTML table. Rows whose position is in `shaded` get a yellow background."""
    header = "".join(f"<th>{name}</th>" for name in headers)
    body = ""
    for i, row in enumerate(rows):
        row_class = ' class="changed"' if i in shaded else ""
        body += f"<tr{row_class}>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
    return f'<table class="demo-table"><tr>{header}</tr>{body}</table>'


def slang_pieces(text, translate=False):
    """Split a post into (piece, tag) pairs for highlighting: slang gets a tag, other text gets None.

    With translate=True, each slang term is swapped for its plain words from slang.csv.
    """
    pieces = []
    end_of_last = 0
    for match in SLANG_RE.finditer(text):
        pieces.append((text[end_of_last:match.start()], None))
        if translate:
            pieces.append((PLAIN[clean_term(match.group())], "plain words"))
        else:
            pieces.append((match.group(), "slang"))
        end_of_last = match.end()
    pieces.append((text[end_of_last:], None))
    return pieces


def slang_summary(text):
    """Slang-heavy or plain (the automatic flag from notebook 02), and what each term means."""
    terms = find_slang(text)
    if not terms:
        return "<p><b>Plain post</b>: no terms from the slang list.</p>"
    rows = [(f"<b>{term}</b>", html.escape(MEANINGS[term])) for term in terms]
    return f"<p><b>Slang-heavy post</b>: {len(terms)} slang term(s).</p>" + html_table(["Term", "Meaning"], rows)


def verdict_table(verdicts, seconds):
    """Each model's verdict and the detail behind it, plus how long all the models took."""
    rows = [(model, pill(label), html.escape(detail)) for model, (label, detail) in verdicts.items()]
    return html_table(["Model", "Verdict", "Details"], rows) + f'<p class="note">All models ran in {seconds:.1f} s on this Mac.</p>'


def comparison_table(before, after):
    """Verdicts on the original post and on the translated one, with the rows that changed shaded."""
    rows = []
    changed = []
    for i, model in enumerate(before):
        old_label, new_label = before[model][0], after[model][0]
        rows.append((model, pill(old_label), pill(new_label), "changed" if old_label != new_label else ""))
        if old_label != new_label:
            changed.append(i)
    return html_table(["Model", "Original post", "Slang translated", ""], rows, shaded=changed)


# ---------------------------------------------------------------------------
# 4. What the buttons do
# ---------------------------------------------------------------------------

def clean_post(text):
    """Lowercase the post, as the dataset author did with every post."""
    text = text.strip().lower()
    if not text:
        raise gr.Error("Paste a post first.")
    return text


def show_results(text):
    """Run every model on the post. Returns what the slang, verdict and confidence sections show."""
    start = time.time()
    verdicts, probabilities = run_models(text)
    seconds = time.time() - start
    screen = (
        slang_pieces(text),
        slang_summary(text),
        verdict_table(verdicts, seconds),
        probabilities["few-shot"],
        probabilities["adapter off"],
        probabilities["adapter on"],
    )
    return screen, verdicts


def analyze(text):
    """The Analyze button: run every model and hide the translation section."""
    screen, _ = show_results(clean_post(text))
    return screen + (gr.Column(visible=False), None, "")


def translate(text):
    """The Translate button: run every model on the post, then again with the slang in plain words."""
    text = clean_post(text)
    if not find_slang(text):
        raise gr.Error("This post has no terms from the slang list, so there is nothing to translate.")
    screen, verdicts = show_results(text)
    plain_verdicts, _ = run_models(translate_slang(text))
    translated = slang_pieces(text, translate=True)
    return screen + (gr.Column(visible=True), translated, comparison_table(verdicts, plain_verdicts))


def backup_table():
    """The backup posts, with the hand label and each model's stored prediction from the evaluation."""
    test = load_test()
    posts = test.set_index("post_id").loc[list(BACKUP_POSTS)]
    table = pd.DataFrame({"Post": posts["text"], "Hand label": posts["label"]})
    for name, model in MODELS.items():
        table[name] = load_preds(model, test).set_index("post_id")["pred_label"]  # lines up by post_id
    table["Why it's here"] = list(BACKUP_POSTS.values())
    return table.reset_index(drop=True)


BACKUP = backup_table()


def load_backup_post(event: gr.SelectData):
    """Clicking a backup post puts it in the post box and switches to the demo tab."""
    row = event.index[0]
    return BACKUP.loc[row, "Post"], gr.Tabs(selected="demo")


# ---------------------------------------------------------------------------
# 5. The screen
# ---------------------------------------------------------------------------

with gr.Blocks(title="SlangSense demo") as demo:
    gr.Markdown("# SlangSense · live demo\nPaste a crypto post to see how each model reads it, and whether its slang trips them up.")

    with gr.Tabs() as tabs:
        with gr.Tab("Live demo", id="demo"):
            post_box = gr.Textbox(
                label="Crypto post",
                lines=2,
                placeholder="diamond hands, hodl till we moon 🚀",
                info="Lowercased before the models see it, like every post in the dataset.",
            )
            with gr.Row():
                analyze_button = gr.Button("Analyze", variant="primary")
                translate_button = gr.Button("Translate the slang")

            gr.Markdown("## Slang detector")
            slang_view = gr.HighlightedText(
                show_label=False, color_map={"slang": "orange"}, show_legend=False, show_inline_category=False
            )
            slang_info = gr.HTML(apply_default_css=False)

            gr.Markdown("## Verdicts")
            verdict_view = gr.HTML(apply_default_css=False)

            gr.Markdown(
                "## How sure is the LLM?\n"
                "Probabilities come from the model's scores for the first word of its reply. "
                "Adapter OFF is the untrained base model and adapter ON is the fine-tune. They get the same post and the same "
                "prompt, so the adapter is the only difference."
            )
            with gr.Row():
                fewshot_bars = gr.Label(label="Base Qwen · few-shot prompt", num_top_classes=3)
                adapter_off_bars = gr.Label(label="Adapter OFF · zero-shot prompt", num_top_classes=3)
                adapter_on_bars = gr.Label(label="Adapter ON · zero-shot prompt", num_top_classes=3)

            with gr.Column(visible=False) as translate_section:
                gr.Markdown("## Slang translated\nEach slang term is swapped for plain words, and every model runs again.")
                translated_view = gr.HighlightedText(
                    show_label=False, color_map={"plain words": "green"}, show_legend=False, show_inline_category=False
                )
                comparison_view = gr.HTML(apply_default_css=False)

        with gr.Tab("Backup posts", id="backup"):
            gr.Markdown(
                "Test posts where the models disagree. The labels are the **stored predictions** that were scored "
                "in the evaluation. Click a post to run it live in the demo tab."
            )
            widths = ["26%", "8%"] + ["8%"] * len(MODELS) + ["26%"]  # post, hand label, five models, note
            backup_view = gr.Dataframe(BACKUP, interactive=False, wrap=True, column_widths=widths, max_height=900)

    outputs = [
        slang_view, slang_info, verdict_view,
        fewshot_bars, adapter_off_bars, adapter_on_bars,
        translate_section, translated_view, comparison_view,
    ]
    analyze_button.click(analyze, inputs=post_box, outputs=outputs)
    translate_button.click(translate, inputs=post_box, outputs=outputs)
    backup_view.select(load_backup_post, outputs=[post_box, tabs]).then(analyze, inputs=post_box, outputs=outputs)


# Colors for the verdict tags and the shaded rows. They read well in light and dark mode.
CSS = """
.pill { display: inline-block; padding: 2px 12px; border-radius: 999px; color: white; font-weight: 600; }
.pill.bullish { background: #15803d; }
.pill.bearish { background: #b91c1c; }
.pill.neutral { background: #64748b; }
.pill.INVALID { background: #a16207; }
.demo-table { width: 100%; border-collapse: collapse; margin: 4px 0 8px; color: var(--body-text-color); }
.demo-table th, .demo-table td { text-align: left; padding: 8px 12px; border-bottom: 1px solid var(--border-color-primary); }
.demo-table tr.changed td { background: rgba(250, 204, 21, 0.3); }
.note { color: var(--body-text-color-subdued); font-size: 0.9em; }
"""

# The first run on the Mac GPU is slow while it warms up, so get it out of the way before the talk
print("Warming up...")
run_models("gm frens, wen moon")

demo.launch(inbrowser=True, theme=gr.themes.Soft(), css=CSS)
