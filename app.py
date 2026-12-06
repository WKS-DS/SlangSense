"""SlangSense live demo: paste a crypto post and see how every model reads it.

Run from the repo root:  uv run python app.py
The app opens in the browser at http://127.0.0.1:7860 and runs only on this computer.
It needs the fine-tuned adapter from notebook 05c in models.nosync/lora_adapter_teacher/ (see the README).
"""

import html
import logging
import time

# Hide a harmless notice from torch saying a feature we don't use isn't supported on macOS
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").addFilter(lambda record: False)
import gradio as gr
import pandas as pd
from transformers import AutoTokenizer, pipeline
from transformers.utils import logging as transformers_logging
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.evaluate import load_preds, load_test
from src.labels import CRYPTOBERT_LABELS, FINBERT_LABELS, LABELS, parse_reply, vader_label
from src.prompts import ask_llm_with_probabilities
from src.qwen import ADAPTER_DIR, QWEN, load_base_model, load_finetuned_model
from src.slang import MEANINGS, PLAIN, SLANG_RE, clean_term, find_slang, translate_slang

transformers_logging.set_verbosity_error()  # hide notices about weights the classifiers don't use
transformers_logging.disable_progress_bar()

# The models in the verdict table: the name of each one's stored test-set predictions in results/,
# and a short description shown under its name
MODELS = {
    "VADER": ("vader", "word-score list (2014)"),
    "FinBERT": ("finbert", "BERT trained on financial news"),
    "CryptoBERT": ("cryptobert", "BERT trained on 2M posts from this dataset"),
    "Qwen few-shot": ("llm_fewshot", "1.5B LLM, prompted with 6 examples"),
    "Qwen fine-tuned": ("llm_lora_teacher", "same LLM + LoRA, trained on 30k teacher-labeled posts"),
}

# Backup posts: test posts where the models disagree (candidates found in notebook 07),
# with a note on why each one is worth showing
BACKUP_POSTS = {
    808656: "The slide 2 post. VADER counts \"funny\" and \"ready\" as positive; FinBERT shrugs.",
    1015993: "VADER reads \"lmfao\" as positive. FinBERT doesn't know \"pump and dump\".",
    378305: "Only FinBERT misses \"fud\". The first fine-tune, trained on author tags, called it bullish.",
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

# Two copies of Qwen, each set up exactly as it was evaluated (see src/qwen.py):
# the base model in 16 bits (notebook 04), and the fine-tune on 4-bit-rounded weights (notebook 05c)
tokenizer = AutoTokenizer.from_pretrained(QWEN)
base_model = load_base_model()
finetuned_model = load_finetuned_model()


# ---------------------------------------------------------------------------
# 2. Run the models on one post
# ---------------------------------------------------------------------------

def ask_qwen(model, text, few_shot=False):
    """Ask a copy of Qwen about one post. Returns the label, the raw reply and the probability of each label."""
    reply, probabilities = ask_llm_with_probabilities(model, tokenizer, text, few_shot)
    return parse_reply(reply), reply, probabilities


def run_models(text):
    """Every model's verdict on one post, the same way each was run on the test set.

    Returns the verdicts as {model: (label, details)} and Qwen's probabilities for three setups.
    """
    compound = vader.polarity_scores(text)["compound"]
    finbert_out = finbert(text, truncation=True)[0]
    cryptobert_out = cryptobert(text, truncation=True, max_length=128)[0]  # CryptoBERT reads up to 128 tokens

    fewshot_label, fewshot_reply, fewshot_probs = ask_qwen(base_model, text, few_shot=True)
    lora_label, lora_reply, lora_probs = ask_qwen(finetuned_model, text)
    with finetuned_model.disable_adapter():  # the same 4-bit copy with the adapter switched off
        _, _, adapter_off_probs = ask_qwen(finetuned_model, text)

    verdicts = {
        "VADER": (vader_label(compound), f"compound score {compound:+.2f}"),
        "FinBERT": (FINBERT_LABELS[finbert_out["label"]], f"{finbert_out['score']:.0%} confidence"),
        "CryptoBERT": (CRYPTOBERT_LABELS[cryptobert_out["label"]], f"{cryptobert_out['score']:.0%} confidence"),
        "Qwen few-shot": (fewshot_label, f'replied "{fewshot_reply}"'),
        "Qwen fine-tuned": (lora_label, f'replied "{lora_reply}"'),
    }
    probabilities = {"few-shot": fewshot_probs, "adapter off": adapter_off_probs, "adapter on": lora_probs}
    return verdicts, probabilities


# ---------------------------------------------------------------------------
# 3. Turn the results into what the screen shows (HTML, styled by the CSS at the bottom)
# ---------------------------------------------------------------------------

def tag(label):
    """A label as a small colored tag."""
    return f'<span class="tag {label}">{label}</span>'


def section(title, caption=""):
    """A section heading, with an optional line of explanation under it."""
    caption_html = f'<p class="caption">{caption}</p>' if caption else ""
    return f'<h2 class="section-title">{title}</h2>{caption_html}'


def html_table(headers, rows, shaded=()):
    """A simple HTML table. Rows whose position is in `shaded` get a yellow background."""
    header = "".join(f"<th>{name}</th>" for name in headers)
    body = ""
    for i, row in enumerate(rows):
        row_class = ' class="changed"' if i in shaded else ""
        body += f"<tr{row_class}>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
    return f'<table class="results-table"><tr>{header}</tr>{body}</table>'


def marked_post(text, translate=False):
    """The post with its slang terms marked. With translate=True, each term is swapped for its plain words."""
    pieces = []
    end_of_last = 0
    for match in SLANG_RE.finditer(text):
        pieces.append(html.escape(text[end_of_last:match.start()]))
        if translate:
            pieces.append(f'<mark class="plain">{html.escape(PLAIN[clean_term(match.group())])}</mark>')
        else:
            pieces.append(f'<mark class="slang">{html.escape(match.group())}</mark>')
        end_of_last = match.end()
    pieces.append(html.escape(text[end_of_last:]))
    return f'<p class="post">{"".join(pieces)}</p>'


def slang_section(text):
    """The post with its slang marked, slang-heavy or plain (the flag from notebook 02), and each term's meaning."""
    terms = find_slang(text)
    if not terms:
        return section("Slang detector") + marked_post(text) + '<p class="caption">Plain post: no terms from the slang list.</p>'
    count = f"{len(terms)} slang term" + ("s" if len(terms) > 1 else "")
    rows = [(f"<b>{term}</b>", html.escape(MEANINGS[term])) for term in terms]
    return (section("Slang detector") + marked_post(text) + f'<p class="caption">Slang-heavy post: {count}.</p>'
            + html_table(["Term", "Meaning"], rows))


def verdict_section(verdicts, seconds):
    """Each model's verdict and the detail behind it, plus how long all the models took."""
    rows = []
    for model, (label, detail) in verdicts.items():
        name = f'{model}<span class="model-note">{MODELS[model][1]}</span>'
        rows.append((name, tag(label), f'<span class="detail">{html.escape(detail)}</span>'))
    timing = f'<p class="caption">All models ran in {seconds:.1f} s on this Mac.</p>'
    return section("Verdicts") + html_table(["Model", "Verdict", "Details"], rows) + timing


def probability_bars(title, subtitle, probabilities):
    """One setup's probability for each label, as bars in a fixed order so the setups line up."""
    top_label = max(probabilities, key=probabilities.get)
    rows = ""
    for label in LABELS:
        share = probabilities[label]
        row_class = "bar-row top" if label == top_label else "bar-row"
        rows += (f'<div class="{row_class}"><span class="bar-label">{label}</span>'
                 f'<span class="bar-track"><span class="bar-fill {label}" style="width: {share:.0%}"></span></span>'
                 f'<span class="number">{share:.0%}</span></div>')
    return f'<div class="bars"><p class="bars-title">{title}</p><p class="caption">{subtitle}</p>{rows}</div>'


def confidence_section(probabilities):
    """Qwen's label probabilities: few-shot, then the fine-tune with its adapter switched off and on."""
    caption = ("Each label's probability, from the model's scores for the first word of its reply. "
               "Adapter off and on use the same post, prompt and 4-bit copy of Qwen, so the adapter is the only difference.")
    return (section("LLM confidence", caption) + '<div class="bars-grid">'
            + probability_bars("Few-shot", "base model, 6 examples in the prompt", probabilities["few-shot"])
            + probability_bars("Adapter off", "zero-shot prompt", probabilities["adapter off"])
            + probability_bars("Adapter on", "zero-shot prompt, the fine-tune", probabilities["adapter on"])
            + "</div>")


def translation_section(text, before, after):
    """The post with its slang in plain words, and each model's verdict before and after, changes shaded."""
    rows = []
    changed = []
    for i, model in enumerate(before):
        old_label, new_label = before[model][0], after[model][0]
        rows.append((model, tag(old_label), tag(new_label), "changed" if old_label != new_label else ""))
        if old_label != new_label:
            changed.append(i)
    caption = "Each slang term is swapped for its plain words from data/slang.csv, and every model runs again."
    return (section("Slang translated", caption) + marked_post(text, translate=True)
            + html_table(["Model", "Original post", "Slang translated", ""], rows, shaded=changed))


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
    """Run every model on the post. Returns the slang, verdict and confidence sections, and the verdicts."""
    start = time.time()
    verdicts, probabilities = run_models(text)
    seconds = time.time() - start
    screen = (
        gr.HTML(visible=False),  # hide the hint shown before the first post
        gr.Column(visible=True),  # show the results
        slang_section(text),
        verdict_section(verdicts, seconds),
        confidence_section(probabilities),
    )
    return screen, verdicts


def analyze(text):
    """The Analyze button: run every model and hide the translation section."""
    screen, _ = show_results(clean_post(text))
    return screen + (gr.Column(visible=False), "")


def translate(text):
    """The Translate button: run every model on the post, then again with the slang in plain words."""
    text = clean_post(text)
    if not find_slang(text):
        raise gr.Error("This post has no terms from the slang list, so there is nothing to translate.")
    screen, verdicts = show_results(text)
    plain_verdicts, _ = run_models(translate_slang(text))
    return screen + (gr.Column(visible=True), translation_section(text, verdicts, plain_verdicts))


def backup_table():
    """The backup posts, with the hand label and each model's stored prediction from the evaluation."""
    test = load_test()
    posts = test.set_index("post_id").loc[list(BACKUP_POSTS)]
    table = pd.DataFrame({"Post": posts["text"], "Hand label": posts["label"]})
    for name, (model, _) in MODELS.items():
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

HEADER = """
<header class="masthead">
  <h1>SlangSense</h1>
  <p class="lede">Paste a crypto post to compare how five sentiment models read it, and whether its slang trips them up.</p>
  <p class="byline">DATA 575 final project · Gonzaga University</p>
</header>
"""

with gr.Blocks(title="SlangSense") as demo:
    gr.HTML(HEADER, apply_default_css=False)

    with gr.Tabs() as tabs:
        with gr.Tab("Live demo", id="demo"):
            post_box = gr.Textbox(
                label="Post",
                lines=2,
                placeholder="diamond hands, hodl till we moon 🚀",
                info="Lowercased before the models see it, like every post in the dataset.",
            )
            with gr.Row():
                analyze_button = gr.Button("Analyze", variant="primary", scale=0, min_width=140)
                translate_button = gr.Button("Translate the slang", scale=0, min_width=180)
            hint = gr.HTML('<p class="caption">Paste a post above, or click one in the Backup posts tab.</p>',
                           apply_default_css=False)

            with gr.Column(visible=False) as results:
                slang_view = gr.HTML(apply_default_css=False)
                verdict_view = gr.HTML(apply_default_css=False)
                confidence_view = gr.HTML(apply_default_css=False)
            with gr.Column(visible=False) as translate_results:
                translation_view = gr.HTML(apply_default_css=False)

        with gr.Tab("Backup posts", id="backup"):
            gr.HTML('<p class="caption">Test posts where the models disagree. The labels are the stored predictions '
                    "that were scored in the evaluation. Click a post to run it live in the demo tab.</p>",
                    apply_default_css=False)
            # Post, hand label, VADER, FinBERT, CryptoBERT, the two Qwens, and the note
            widths = ["20%", "8%", "8.5%", "9%", "11%", "9.5%", "9.5%", "24.5%"]
            backup_view = gr.Dataframe(BACKUP, interactive=False, wrap=True, column_widths=widths, max_height=900,
                                       elem_id="backup-table")

    outputs = [hint, results, slang_view, verdict_view, confidence_view, translate_results, translation_view]
    analyze_button.click(analyze, inputs=post_box, outputs=outputs)
    translate_button.click(translate, inputs=post_box, outputs=outputs)
    backup_view.select(load_backup_post, outputs=[post_box, tabs]).then(analyze, inputs=post_box, outputs=outputs)


# The look: white and near-black, with color only where it means something (green bullish,
# red bearish, gray neutral, amber slang). IBM Plex loads from Google Fonts; offline, the
# Mac's own font takes over.
THEME = gr.themes.Base(
    neutral_hue=gr.themes.colors.gray,
    radius_size=gr.themes.sizes.radius_sm,
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#ffffff",
    body_text_color="#111827",
    block_shadow="none",
    block_border_width="0px",
    block_label_background_fill="transparent",
    block_label_border_width="0px",
    block_title_text_color="#111827",
    input_background_fill="#ffffff",
    input_border_width="1px",
    input_border_color="#d1d5db",
    input_border_color_focus="#111827",
    input_shadow="none",
    input_shadow_focus="none",
    button_primary_background_fill="#111827",
    button_primary_background_fill_hover="#374151",
    button_primary_text_color="#ffffff",
    button_primary_border_color="#111827",
    button_border_width="1px",
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_hover="#f3f4f6",
    button_secondary_border_color="#d1d5db",
    button_secondary_text_color="#111827",
    color_accent="#111827",
    color_accent_soft="#f3f4f6",
    loader_color="#111827",
)

CSS = """
.gradio-container { max-width: 1040px !important; width: 100% !important; margin: 0 auto !important; }
.masthead { padding: 8px 0 4px; }
.masthead h1 { font-size: 2rem; font-weight: 600; letter-spacing: -0.02em; margin: 0 0 6px; color: #111827; }
.masthead .lede { font-size: 1.05rem; color: #374151; margin: 0 0 4px; }
.masthead .byline { font-size: 0.85rem; color: #6b7280; margin: 0; }
.section-title { font-size: 1.15rem; font-weight: 600; color: #111827; margin: 4px 0 4px;
                 padding-top: 18px; border-top: 1px solid #e5e7eb; }
.caption { font-size: 0.9rem; color: #6b7280; margin: 4px 0 10px; }
.post { font-size: 1.05rem; color: #111827; margin: 10px 0 6px; line-height: 1.7; }
mark { color: #111827; padding: 1px 3px; border-radius: 3px; }
mark.slang { background: #fdf0c9; border-bottom: 2px solid #d4a017; }
mark.plain { background: #e3f2e8; border-bottom: 2px solid #2f855a; }
.results-table { min-width: 60%; border-collapse: collapse; margin: 6px 0 4px; color: #111827; }
.results-table th { text-align: left; font-size: 0.8rem; font-weight: 600; color: #6b7280;
                    padding: 6px 32px 6px 0; border-bottom: 1px solid #d1d5db; }
.results-table td { text-align: left; padding: 10px 32px 10px 0; border-bottom: 1px solid #f0f1f3; vertical-align: top; }
.results-table tr.changed td { background: #fef6d8; }
.model-note { display: block; font-size: 0.8rem; color: #6b7280; margin-top: 2px; }
.detail { color: #374151; }
.number { font-family: var(--font-mono); font-size: 0.9em; }
.tag { display: inline-block; padding: 1px 8px; border-radius: 4px; font-weight: 600; font-size: 0.9rem; }
.tag.bullish { background: #e3f2e8; color: #14532d; }
.tag.bearish { background: #fbe7e7; color: #7f1d1d; }
.tag.neutral { background: #eef0f3; color: #374151; }
.tag.INVALID { background: #fdf0c9; color: #713f12; }
.bars-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 28px; margin-top: 8px; }
.bars-title { font-weight: 600; color: #111827; margin: 0; }
.bar-row { display: grid; grid-template-columns: 64px 1fr 40px; align-items: center; gap: 10px;
           margin: 6px 0; color: #6b7280; }
.bar-row.top { color: #111827; font-weight: 600; }
.bar-track { height: 8px; background: #f0f1f3; border-radius: 4px; overflow: hidden; }
.bar-fill { display: block; height: 100%; border-radius: 4px; }
.bar-fill.bullish { background: #2f855a; }
.bar-fill.bearish { background: #c53030; }
.bar-fill.neutral { background: #9ca3af; }
.bar-row .number { text-align: right; }
#backup-table * { font-family: var(--font) !important; }
#backup-table th, #backup-table th * { font-size: 0.85rem; word-break: normal !important; overflow-wrap: normal !important; }
@media (max-width: 720px) { .bars-grid { grid-template-columns: 1fr; } }
"""

# The page is designed in light colors (easier to read on a projector), so always open it in light mode
FORCE_LIGHT = """
() => {
    const url = new URL(window.location);
    if (url.searchParams.get("__theme") !== "light") {
        url.searchParams.set("__theme", "light");
        window.location.replace(url);
    }
}
"""

# The first run on the Mac GPU is slow while it warms up, so get it out of the way before the talk
print("Warming up...")
run_models("gm frens, wen moon")

demo.launch(inbrowser=True, theme=THEME, css=CSS, js=FORCE_LIGHT, footer_links=[])
