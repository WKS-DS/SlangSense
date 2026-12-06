# SlangSense

**Fine-tuning small open-weight LLMs to read crypto sentiment and slang.**

Can a small, fine-tuned LLM read crypto slang better than standard sentiment tools?

Crypto social media has its own language: *HODL*, *FUD*, *rekt*, *WAGMI*, *rug pull*, *diamond hands*. General-purpose sentiment tools often misread it. This project fine-tunes a small open-weight language model (1–3B parameters) with LoRA to classify crypto posts as **bullish**, **bearish**, or **neutral**, and measures whether it beats general, finance, and crypto-specific baselines, especially on slang-heavy posts.

> DATA 575 (AI as Data Science: NLP to LLM), Gonzaga University · Final project

---

## Research question

Does LoRA fine-tuning a small open-weight LLM on crypto posts improve sentiment classification over:

1. a general rule-based tool (**VADER**),
2. a finance-domain model (**FinBERT**),
3. a crypto-domain model (**CryptoBERT**), and
4. the same LLM with **zero-shot** and **few-shot** prompting?

And does the gap change between **slang-heavy** and **plain** posts?

---

## Approach

| Model | Type | Role |
|---|---|---|
| VADER | Rule-based lexicon | General baseline |
| FinBERT | BERT fine-tuned on financial text | Finance baseline |
| CryptoBERT | BERTweet fine-tuned on crypto posts | Crypto baseline |
| LLM, zero-shot | Small instruct LLM, prompt only | Prompting baseline |
| LLM, few-shot | Same LLM + labeled examples in the prompt | Prompting baseline |
| LLM + LoRA, author tags | Same LLM, fine-tuned with QLoRA on the dataset's author tags | Comparison: what training on the tags does |
| Teacher LLM | A 10× larger LLM, few-shot, given the hand-labeling guide's definitions | Relabels the training data |
| **LLM + LoRA, teacher labels** | Same small LLM, fine-tuned with QLoRA on the teacher's labels | **Main model** |

Every model writes its predictions in the same format, and a single evaluation script scores all of them on the same hand-labeled test set. One labeling guide defines both the test set's hand labels and, through the teacher, the main model's training labels.

```
StockTwits crypto posts
        │
   Data prep ──► train / val / held-out pool
        │                         │
        │                  Hand-labeled test set (300 posts, half slang-heavy)
        │                  Hand-labeled check set (150 posts, vets the teacher)
        │
   Teacher LLM relabels train / val with the labeling guide's definitions
        │
   ┌────────┬─────────┬────────────┬──────────────┬──────────────────────────┐
 VADER   FinBERT  CryptoBERT  LLM zero/few-shot  LLM + LoRA (tags / teacher labels)
   └────────┴─────────┴────────────┴──────────────┴──────────────────────────┘
        │
   One evaluation script ──► metrics, slang vs plain, error analysis
```

---

## Data

- **Training data:** [`ElKulako/stocktwits-crypto`](https://huggingface.co/datasets/ElKulako/stocktwits-crypto), 1.33M StockTwits crypto posts (Nov 2021 – Jun 2022), MIT license. The labels are the authors' own tags: **bullish** or **bearish**, plus **neutral** for posts the author left untagged ([source](https://huggingface.co/datasets/ElKulako/stocktwits-crypto/discussions/3)). After removing duplicates, balanced samples are drawn for training (30k posts) and validation (3k).
- **Teacher labels:** because the author tags define neutral as "untagged", a larger LLM (Qwen2.5-14B-Instruct) relabels the same 30k + 3k posts using the hand-labeling guide's definitions. Before it relabels anything, it has to beat the small LLM on a separate 150-post hand-labeled check set; it scored 0.612 macro-F1 against 0.596. Its labels agree with the author tags on 54% of training posts.
- **Slang:** [`data/slang.csv`](data/slang.csv) lists 118 crypto slang terms (*hodl*, *fud*, *rekt*, *wagmi*, *diamond hands*, ...) with their meanings, plus a short plain-English replacement for each that the demo uses to translate slang. About 7% of all posts contain at least one.
- **Test set:** 300 posts from a separate held-out pool, labeled by hand without seeing the author tags: 149 slang-heavy and 151 plain, with 79 bullish, 62 bearish and 159 neutral. Slang is oversampled on purpose, so results are reported for each group separately. The author's tag is kept for comparison.
- **Known caveats:**
  - Author tags are noisy, and "neutral" really means "untagged", so models trained on these tags learn that noise. The hand-labeled test set measures real sentiment instead.
  - CryptoBERT was fine-tuned on posts sampled from this same StockTwits dataset and dates (its model card says so), so it may have seen some test posts and its scores may be optimistic. It stays in the comparison because no other well-used three-label crypto classifier exists, and the overlap could only help it.
  - The teacher's labels have mistakes of their own. It calls about half the hand-labeled neutral posts bullish or bearish, and the fine-tune learns that habit. The teacher is the 14B model because no GPU with room for the 32B was free; it passed its check by a small margin on only 150 posts.
  - The dataset was lowercased, and cashtags, usernames and URLs were removed before release.
  - Half the test set is slang-heavy by design, far above the natural rate of about 7%, so a single combined score over-represents slang. That's why results are reported for each group.
  - The hand labels are 53% neutral (79 bullish, 62 bearish, 159 neutral). Bearish has only about 30 posts per group, so its per-group scores are noisy. Macro-F1 weights the three labels equally, so always guessing neutral scores only 0.23.
  - One person labeled the test set and the check set, and some short posts are hard to call without the price at the time.
  - With 300 test posts, each score's 95% range is about ±0.05, so smaller gaps between models are within noise.
  - Each fine-tune's validation loss is measured against its own training labels (the author tags or the teacher's labels), so it shows how well the model learned those labels, not how well it reads sentiment.

---

## Evaluation

- Macro-F1 (primary) and per-class precision / recall / F1
- Confusion matrices
- Every metric reported separately for slang-heavy and plain posts
- How common slang is across the full dataset
- Agreement between authors' own tags and hand labels
- Invalid-output rate for the LLM (replies that aren't a valid label)
---

## Results

Macro-F1 on the 300 hand-labeled test posts (higher is better; always guessing neutral scores 0.23). The range in brackets is a 95% bootstrap range: how much the score could move with a different sample of 300 posts. The last column scores each model against the authors' own tags instead of the hand labels.

| Model | All posts (95% range) | Slang-heavy | Plain | vs. author tags |
|---|---|---|---|---|
| Teacher LLM (14B, few-shot) | 0.60 (0.54 to 0.66) | 0.59 | 0.60 | 0.54 |
| **LLM + LoRA, teacher labels** (main model) | **0.59 (0.53 to 0.65)** | 0.57 | 0.60 | 0.50 |
| LLM few-shot | 0.54 (0.48 to 0.60) | 0.54 | 0.53 | 0.42 |
| LLM zero-shot | 0.52 (0.46 to 0.57) | 0.50 | 0.52 | 0.44 |
| LLM + LoRA, author tags | 0.49 (0.44 to 0.55) | 0.51 | 0.47 | 0.59 |
| CryptoBERT* | 0.47 (0.41 to 0.52) | 0.47 | 0.44 | 0.72 |
| Author tags (as a model) | 0.45 (0.39 to 0.51) | 0.50 | 0.40 | n/a |
| VADER | 0.40 (0.33 to 0.45) | 0.40 | 0.38 | 0.37 |
| FinBERT | 0.37 (0.31 to 0.42) | 0.30 | 0.42 | 0.27 |

\*Trained on posts from the same dataset, so likely optimistic. The small LLM is Qwen2.5-1.5B-Instruct in every LLM row; the teacher is Qwen2.5-14B-Instruct. None of the 1,500 LLM replies was an invalid label. Full numbers, including per-label F1, are in [`results/metrics.csv`](results/metrics.csv).

![Macro-F1 by model with 95% ranges](results/figures/macro_f1_by_model.png)

**What the results show**

- **Fine-tuning works once the training labels follow the test set's definitions.** Trained on the teacher's labels, the fine-tune scores 0.59, up from 0.49 on the author tags. It beats the author-tag fine-tune and CryptoBERT in 100% of bootstrap resamples and the few-shot prompt in 97%. It lands within noise of its teacher, a model about 10 times larger, and runs on a laptop in 0.3 s per post.
- **Fine-tuning on the author tags teaches the tags.** That fine-tune converged (validation loss fell from 0.89 to 0.23), but it only learned to copy the tags: scored against them, its macro-F1 is 0.59. The teacher-label fine-tune scores lower against the tags (0.50) than against the hand labels ([figure](results/figures/hand_vs_author_tags.png)).
- **A prompted small LLM already beats every baseline.** With no training at all, zero-shot and few-shot prompting beat CryptoBERT in 95% and 98% of resamples, even though CryptoBERT was trained on 2 million posts from this dataset.
- **The author tags are poor sentiment labels.** They match the hand labels on only 45% of posts, both on the test set and on the 150 new check-set posts, and about half the posts tagged bullish or bearish are neutral by hand. Label quality mattered more than anything else.
- **Slang isn't the hard part; neutral is.** Only FinBERT does clearly worse on slang. On average a post is missed by the same number of models in both groups. Even the teacher and its student find only about a third of the neutral posts, and 10 of the 12 posts every model misses are neutral by hand.

![Macro-F1 on slang-heavy vs. plain posts](results/figures/slang_vs_plain.png)

---

## Project structure

```
SlangSense/
├── app.py         # live demo (Gradio)
├── data/          # processed splits, hand-labeled test set, slang list (raw data not committed)
├── notebooks/     # one notebook per stage
├── src/           # shared code: label mapping, slang finder, LLM prompt and reply parser, loading Qwen, evaluation
├── results/       # predictions, metrics, figures
└── README.md
```

---

## Getting started

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 (uv can install it for you).

```bash
git clone https://github.com/WKS-DS/SlangSense.git
cd SlangSense

# Optional: keeps the environment out of iCloud sync if the folder is on a synced Mac Desktop.
# Skip this line to use uv's default .venv folder.
export UV_PROJECT_ENVIRONMENT=venv.nosync

uv sync
```

Open the notebooks in VS Code, select the environment's Python (`venv.nosync` or `.venv`) as the kernel, and run them in order:

| Notebook | What it does | Runs on |
|---|---|---|
| `01_data_prep.ipynb` | Downloads and cleans the dataset; writes the train / val / test-pool splits | Mac, about 1 minute |
| `02_test_set.ipynb` | Flags crypto slang, measures how common it is, and draws the 300-post test set. After hand-labeling, checks the labels and writes `data/test_hand_labeled.csv` | Mac, under 1 minute |
| `03_baselines.ipynb` | Runs VADER, FinBERT and CryptoBERT on the test set, also scores the author tags, and compares them all with `src/evaluate.py` | Mac, about 1 minute (plus a one-time ~1 GB model download) |
| `04_llm_prompting.ipynb` | Asks Qwen2.5-1.5B-Instruct to label the test posts, zero-shot and few-shot, and scores both next to the baselines | Mac with Apple Silicon (GPU), about 6 minutes (plus a one-time ~3 GB model download) |
| `05_lora_finetune.ipynb` | Fine-tunes the same model on the 30k training posts and their author tags with QLoRA, after two quick convergence tests, then labels and scores the test set | Google Colab with a GPU, about 1 hour on an L4 (a free T4 is slower) |
| `05a_check_set.ipynb` | Draws 150 new posts for hand-labeling as a check set, then scores the author tags and the small LLM on them | Mac, about 3 minutes after labeling |
| `05b_teacher_labels.ipynb` | Checks the teacher LLM on the check set (it must beat the small LLM), then relabels the training and validation posts and scores the teacher on the test set | Google Colab, about 40 minutes on an L4 (uses the 32B teacher on an A100) |
| `05c_lora_teacher.ipynb` | Repeats notebook 05's fine-tune with the teacher's labels, everything else unchanged, then labels and scores the test set | Google Colab, about 1 hour on an L4 |
| `06_evaluation.ipynb` | Scores every model, estimates 95% ranges by bootstrapping, compares slang-heavy and plain posts and the author tags, and looks at the posts every model misses. Saves `results/metrics.csv` and the figures | Mac, under 1 minute |
| `07_demo_check.ipynb` | Checks that the live demo gives the same answers as the evaluated models, shows why the fine-tune needs its 4-bit base weights, and measures latency | Mac with Apple Silicon, about 12 minutes (needs the adapter, see below) |

Notebooks 05, 05b and 05c run on Google Colab, not the Mac: open them from GitHub in Colab (notebook 05 has an *Open in Colab* button at its top). Notebook 05 is set up for the free T4 GPU; the L4 and A100 used for 05b and 05c need Colab Pro (*Runtime → Change runtime type*). They save their outputs to Google Drive (`MyDrive/SlangSense/`). Copy the CSV files to `results/` (the teacher's labels to `data/processed/`), and `adapter_config.json` and `adapter_model.safetensors` from `lora_adapter_teacher/` to `models.nosync/lora_adapter_teacher/` for the demo.

### Live demo

`app.py` is a one-screen demo of the project. It runs only on your computer and needs the main model's adapter in `models.nosync/lora_adapter_teacher/` (see above):

```bash
uv run python app.py
```

It loads every model once, which takes about 15 seconds, then opens http://127.0.0.1:7860 in the browser. Paste a post and click **Analyze** to see:

- **Slang detector:** the post's slang terms highlighted with their meanings, and whether it counts as slang-heavy (the same flag as notebook 02).
- **Verdicts:** VADER, FinBERT, CryptoBERT, few-shot Qwen and the fine-tuned Qwen, each run exactly as in the evaluation.
- **LLM confidence:** each label's probability, from the model's scores for the first word of its reply. It's shown for few-shot Qwen, and for the fine-tune with its adapter switched off and on.

**Translate the slang** replaces each term with the plain words from `data/slang.csv`, runs every model again and highlights the verdicts that change. The **Backup posts** tab lists six test posts where the models disagree, with their stored predictions; clicking one runs it live.

Notebook 07 checks the demo against the evaluation on the 300 test posts. The base model gives the same replies as notebook 04 on all 300. The fine-tune needs one extra step. Colab trained and ran it with the base weights stored in 4 bits, a format the Mac can't run, so `src/qwen.py` rounds the weights to the same 4-bit values. With the rounding, the Mac gives the same label as Colab on all 300 posts. Without it, 31 labels change, mostly bullish calls turning bearish or neutral, because the adapter learned corrections for the rounded weights. (The first fine-tune, trained on the author tags, was even more sensitive: without the rounding it matched Colab on only 191 posts.)

On an Apple M4 Mac with 24 GB of memory, the fine-tune takes 0.3 s per post and the few-shot prompt 0.9 s (medians). One click runs all six models in about 1.5 s.

---

## Future work

- **A stronger teacher, and better neutral labels.** The 14B teacher calls about half the neutral posts bullish or bearish, and its student copies that. A larger teacher (the 32B, when an A100 is free) or a sharper neutral definition in the prompt, checked on the check set, could lift the ceiling.
- **A second labeler** for the test set, to measure how often two people agree and to catch labeling slips.
- **A larger test set**, to narrow the 95% ranges enough to separate the top models.

---

## Status

Complete.

---

## Acknowledgments

- Prof. Joe Dumoulin, DATA 575, Gonzaga University
- Dataset and CryptoBERT by [ElKulako](https://huggingface.co/ElKulako)
- VADER (Hutto & Gilbert, 2014) and FinBERT (Araci, 2019)
