---
license: apache-2.0
language:
- en
base_model: Qwen/Qwen3.5-4B
library_name: transformers
pipeline_tag: text-generation
tags:
- legal
- indian-law
- named-entity-recognition
- information-extraction
- json
- adaption
- autoscientist
datasets:
- opennyaiorg/InLegalNER
model-index:
- name: Nyaya-Extract-4B
  results:
  - task:
      type: token-classification
      name: Legal named entity extraction (JSON)
    dataset:
      name: InLegalNER (test split)
      type: opennyaiorg/InLegalNER
      split: test
    metrics:
    - type: f1
      name: Strict micro-F1 (type + normalized text)
      value: 0.887
    - type: f1
      name: Strict macro-F1
      value: 0.876
---

# Nyaya-Extract-4B

**Nyaya-Extract** turns Indian court judgment text into structured legal entities. You give it a sentence or a judgment preamble. It returns strict JSON listing the parties, judges, lawyers, courts, statutes, provisions, precedents, case numbers, dates, places, organisations and witnesses. Every extracted span is copied word for word from the input.

The model is a LoRA fine-tune of [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), trained with **Adaption AutoScientist**, and merged into full weights. The LoRA adapter alone is in [`adapter/`](./adapter).

| | Strict micro-F1 on the InLegalNER **test** set (4,501 rows, 2,028 judgments) |
|---|---|
| Qwen3.5-4B, untuned (same prompt) | 0.298 (95% CI 0.285–0.311) |
| Qwen3.5-397B, zero-shot with type definitions | 0.412 (0.398–0.428) |
| **Nyaya-Extract-4B (this model)** | **0.887 (0.878–0.894)** |

On a paired, document-level bootstrap over 2,028 judgments, this model is **+0.588** over its untuned base (95% CI +0.572 to +0.604). It is **+0.474** over the 100× larger 397B model. Valid JSON: 99.9%. Spans not found in the input: 0.05%.

## Why this matters

India's courts publish millions of judgments as unstructured PDFs. Before search, citation graphs, case-law analytics or legal-aid triage can work, someone has to answer basic questions: who were the parties, who decided the case, which statutes and sections were applied, and which precedents were cited. Nyaya-Extract does this with a 4B open-weights model that runs on one consumer GPU or a laptop. Because its output is JSON, it plugs straight into downstream tools.

## Entity types

Nyaya-Extract uses the 14 types of the InLegalNER annotation guidelines (Kalamkar et al., 2022):

| Type | Meaning |
|---|---|
| `COURT` | A named court, whether the deciding court or one mentioned. Generic "the court" is not labelled. |
| `PETITIONER` / `RESPONDENT` | Parties to the current case. Co-party suffixes such as "& Ors." are excluded. |
| `JUDGE` | Judges of the current case or of cited cases. |
| `LAWYER` | Counsel for the parties. Labelled in preambles only. |
| `DATE` | Any calendar date. |
| `ORG` | Organisations other than courts: banks, companies, police stations, government departments. |
| `GPE` | Countries, states, cities, districts, villages. |
| `STATUTE` | An Act or code, e.g. "Indian Penal Code". |
| `PROVISION` | Sections, articles, rules, e.g. "Section 302". |
| `PRECEDENT` | A cited case: party names plus citation. |
| `CASE_NUMBER` | Case numbers other than those inside a precedent. |
| `WITNESS` | Witnesses in the current case. |
| `OTHER_PERSON` | Any other named person. |

## Usage

Use the **exact prompt** below, which the model was trained on, with thinking disabled.

```python
import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

mid = "pbasheerabad/nyaya-extract-qwen3.5-4b"
tok = AutoTokenizer.from_pretrained(mid)
model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="auto")

TYPES = "COURT, PETITIONER, RESPONDENT, JUDGE, LAWYER, DATE, ORG, GPE, STATUTE, PROVISION, PRECEDENT, CASE_NUMBER, WITNESS, OTHER_PERSON"
SYSTEM_PROMPT = (
    "You extract legal named entities from Indian court judgment text. "
    'Return only a JSON object of the form {"entities": [{"type": TYPE, "text": SPAN}, ...]}. '
    f"TYPE is one of: {TYPES}. "
    "SPAN must be copied verbatim from the input. List entities in order of appearance; "
    "repeat an entity each time it occurs. Never invent names, statutes or citations. "
    'If there are no entities, return {"entities": []}.'
)

text = "The appellant was convicted by the Sessions Judge, Pune under Section 302 of the Indian Penal Code on 12.03.2009."
prompt = tok.apply_chat_template(
    [{"role": "user", "content": SYSTEM_PROMPT + "\n\nText:\n" + text}],
    add_generation_prompt=True, tokenize=False, enable_thinking=False,
)
ids = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**ids, max_new_tokens=1536, do_sample=False)
print(json.loads(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)))
# {'entities': [{'type': 'COURT', 'text': 'Sessions Judge, Pune'}, {'type': 'PROVISION', 'text': 'Section 302'},
#               {'type': 'STATUTE', 'text': 'Indian Penal Code'}, {'type': 'DATE', 'text': '12.03.2009'}]}
```

Notes:
- **Inputs:** sentence- or paragraph-sized passages, up to about 600 characters for judgment text, and whole preambles. For a full judgment, split it into passages first.
- **Speed:** on Apple silicon, [`mlx-lm`](https://github.com/ml-explore/mlx-lm) loads the same folder and is much faster than PyTorch on MPS.
- **Validation:** check that each `text` occurs in your input. The model almost never invents spans (0.05% on test), but this check costs nothing.

## Evaluation

**Test set.** InLegalNER is expert-annotated, and its test split is **time-split**: its judgments are later than InLegalNER's training judgments and the Supreme Court passages (2005–2016) added to this model's training. It covers Supreme Court, High Court and district court judgments, and includes 441 preambles and 4,060 judgment sentences.

**Metric.** Strict micro-F1 over the multiset of (type, normalised text) pairs for each example. Normalisation collapses whitespace, trims edge punctuation and casefolds. Repeated mentions count each time they occur.

This is a generative-extraction metric. It is **not** the token-level seqeval score reported for span-tagging models such as `en_legal_ner_trf`, so the two numbers are not directly comparable.

**Statistics.** 95% CIs come from a bootstrap over examples. Model-vs-model deltas use a **paired bootstrap that resamples whole documents**, because sentences from one judgment are correlated.

| Test-set slice | Micro-F1 |
|---|---|
| All (4,501 rows) | 0.887 |
| Judgment sentences (4,060 rows) | 0.869 |
| Preambles (441 rows) | 0.920 |

F1 by entity type on test:

| Type | F1 | Support |
|---|---|---|
| LAWYER | 0.964 | 1,798 |
| STATUTE | 0.940 | 975 |
| JUDGE | 0.939 | 590 |
| PROVISION | 0.932 | 1,220 |
| DATE | 0.928 | 1,112 |
| COURT | 0.917 | 1,221 |
| WITNESS | 0.913 | 413 |
| OTHER_PERSON | 0.900 | 1,109 |
| PETITIONER | 0.874 | 862 |
| RESPONDENT | 0.851 | 1,113 |
| CASE_NUMBER | 0.832 | 667 |
| GPE | 0.771 | 721 |
| ORG | 0.753 | 914 |
| PRECEDENT | 0.749 | 650 |

**Independent reproduction.** The [Kaggle notebook](https://www.kaggle.com/code/pavanbasheerabad/nyaya-extract-reproduce-the-headline-result) reruns this model from the published weights on a 500-row test subset, on a Kaggle T4 GPU with PyTorch. It scores 0.903, against 0.901 from our MLX run on the same rows; the difference is +0.003, paired CI −0.001 to +0.010. It also recomputes the full-test table above from the released predictions.

**Model selection.** The model was chosen on the InLegalNER **dev** split only. Test was scored after the choice was final. Every selection rule is timestamped in [`DECISIONS.md`](./DECISIONS.md), written before the result it depended on.

## Training

| | |
|---|---|
| **Base model** | Qwen/Qwen3.5-4B (Apache-2.0) |
| **Method** | LoRA, instruction SFT with loss on completions only, via **Adaption AutoScientist**. AutoScientist searched hyperparameters over 2 iterations; platform win-rate 0.609. |
| **Hyperparameters chosen** | 4 epochs, lr 1e-4, cosine schedule (min ratio 0.1), warmup 0.1, LoRA r = 32, α = 64, dropout 0, all attention and MLP projections |
| **Training data** | 13,217 rows: InLegalNER train (10,995 rows, MIT) plus 2,222 Supreme Court rows built with Adaption Adaptive Data: 1,930 consensus passages and 292 preambles labelled from official court records (see the dataset card) |
| **Experiment** | AutoScientist `aa7e909a-aa0f-4707-a996-7d2de3b83735` |

## Ablation: what the training data contributes

All rows are scored on the full InLegalNER dev split (1,074 rows).

| Run | Training data | Hyperparameters | Dev micro-F1 |
|---|---|---|---|
| (a) | InLegalNER train | AutoScientist search (chose 3 epochs) | 0.894 |
| (a′) | InLegalNER train | fixed, identical to (c) | 0.907 |
| (b) | Adaption-built Supreme Court data only (2,222 rows) | AutoScientist search | 0.602 |
| **(c)** | InLegalNER + (b) | AutoScientist search (chose 4 epochs) | **0.907** |
| (d) | InLegalNER + (b) + Adaption-built High Court data (2,120 rows) | fixed, identical to (c) | 0.909 |
| (e) | Adaptive Data labels only (11,265 rows; no InLegalNER-trained model involved) | fixed, identical to (c) | 0.517 |
| (f) | (e) + 1,041 High Court preambles labelled by Adaptive Data under a preamble Blueprint | fixed, identical to (c) | 0.822 |
| **(f-strict)** | (f) minus every row decided in 2017 or later (264 rows) | fixed, identical to (c) | 0.814 |

**How to read this honestly:**
- **(c) vs (a).** (c) beats (a) by +0.013 on dev (paired CI +0.006 to +0.020). The control run (a′) uses InLegalNER alone with (c)'s exact hyperparameters, and it scores the same as (c): c − a′ = −0.0001, CI −0.005 to +0.005. So that gain came from the 4th epoch, not from the added data.
- **(d) vs (c).** Adding High Court passages is also a statistical tie with (c): d − c = +0.002, CI −0.007 to +0.010. It is directionally better on district-court text and on organisations, precedents and statutes, but none of these differences is significant.
- **Takeaway.** With 11k expert-labelled rows already in training, InLegalNER dev is near the ceiling its own label noise allows. Extra silver data does not move it.
- **(e) asks the opposite question.** How far does Adaption's Adaptive Data alone take the base model, with no expert-labelled training set at all? This test was pre-registered in `DECISIONS.md` before any (e) result existed. On test:

| Test micro-F1 | all (4,501) | judgment sentences (4,060) | preambles (441) |
|---|---|---|---|
| Qwen3.5-4B, untuned | 0.298 | 0.389 | 0.165 |
| Qwen3.5-397B, zero-shot with type definitions | 0.412 | 0.583 | 0.126 |
| (e) Adaptive Data labels only | 0.513 (0.493–0.535) | 0.760 | 0.183 |
| (f) Adaptive Data labels only, + preamble Blueprint | 0.797 (0.786–0.806) | 0.760 | 0.868 |
| **(f-strict) same, without rows decided in 2017 or later** | **0.791** (0.779–0.801) | **0.762** | **0.847** |
| (c) released model, expert data | 0.887 | 0.869 | 0.920 |

- **Against both baselines:** with no expert-labelled training rows, (e) beats the untuned base by **+0.215** (paired CI +0.196 to +0.232) and the 100× larger 397B model by **+0.101** (CI +0.089 to +0.113).
- **On judgment sentences:** (e) closes about three quarters of the gap between the untuned model and the expert-trained one.
- **Where (e) failed was preambles, and why.** (e)'s only preamble labels were 292 Supreme Court preambles labelled from official records, which cover parties and judges only. The dev breakdown showed what this cost: preamble F1 0.254, with LAWYER at 0.19 on 589 of 1,385 preamble mentions.
  - InLegalNER labels only five types in preambles: COURT, PETITIONER, RESPONDENT, JUDGE and LAWYER.
  - Lawyer names carry no honorifics.
  - Our judgment Blueprint followed neither convention: it scored F1 0.198 when it labelled 15 InLegalNER-train preambles.
- **(f) fixes it with a second Blueprint, written only for preambles.** We pre-registered it in `DECISIONS.md` before any (f) data existed.
  - **Pilot.** The Blueprint scored F1 0.750 on 100 held-out train preambles, against a gate of 0.60. It was then frozen.
  - **Labelling.** Adaptive Data labelled 1,337 raw High Court preambles for about 14 credits. 1,041 passed the gates.
  - **Training.** AutoScientist retrained on (e)'s data plus those rows, with (c)'s hyperparameters.
- **Result on test.** The primary, pre-registered comparison is preamble F1 for (f) against (e). These are (f)'s numbers; f-strict, below, is the one we quote.
  - Preambles: 0.183 → 0.868, Δ +0.685, paired CI +0.662 to +0.707. LAWYER rises from 0.077 to 0.956.
  - Judgment sentences: unchanged at 0.760 (Δ −0.000, CI −0.004 to +0.004). This was the pre-registered guardrail.
  - Overall: 0.797. That beats the untuned base by +0.498 (CI +0.482 to +0.514) and the 397B model by +0.384 (CI +0.365 to +0.404). It closes 85% of the gap between the untuned model and the expert-trained one: (0.797 − 0.298) / (0.887 − 0.298).
  - We had predicted preamble F1 of 0.45–0.70 and overall F1 of 0.55–0.62. Both came out higher.
- **Human labels involved in (e), (f) and f-strict.** No InLegalNER row is in their training data. Labels that were used:
  - **Prompt few-shots:** 16 + 8 InLegalNER-train few-shots in the two Blueprints.
  - **Pilots, never trained on:**
    - 100 InLegalNER **dev** rows and 100 train rows used to pilot the judgment Blueprint, which was revised once between the two pilots. Because dev informed the labelling policy, dev scores for these runs may be slightly optimistic. Test was never used.
    - Up to 300 train preambles, used to choose the preamble Blueprint version.
  - **In the training data:** 292 Supreme Court preambles labelled from official court records (metadata, no model).
- **A correction.** 264 of (f)'s High Court rows were decided in 2017 or later, though they came from the corpus's 2012–2016 partitions.
  - A leak check found no shared documents with dev or test.
  - **(f-strict) retrains without those rows.** It was pre-registered before training, including which number we would quote.
    - Preambles: 0.183 → **0.847**, Δ **+0.664**, CI +0.638 to +0.688. LAWYER is 0.943.
    - Judgment sentences: 0.762 (Δ +0.002 against (e), CI −0.002 to +0.006).
    - Overall: **0.791**. That is +0.493 over the untuned base (CI +0.477 to +0.508) and **+0.379 over the 397B model** (CI +0.360 to +0.398). It closes 84% of the gap between the untuned model and the expert-trained one.
  - **f-strict is slightly lower than (f):** −0.006 overall (CI −0.012 to −0.0004) and −0.021 on preambles. Both CIs lie entirely below 0, so under our rule **f-strict is the Adaptive-Data-only number we quote.** It also trained on 150 fewer preambles, so this run cannot tell a date effect from a data-size effect.
  - The released model (c) is unaffected: its added data is Supreme Court only, 2005–2016.
- **(c) remains the release.** On test it beats f-strict by 0.096 overall (CI 0.084 to 0.107), and (f) by 0.090. The LoRA adapters for (f) and (f-strict) are in [`ablations/`](./ablations), so the Adaptive-Data-only result can be checked.

## Limitations

- **English only.** Hindi and other-language judgments are out of scope.
- **Conventions follow InLegalNER.**
  - Lawyers are labelled only in preambles.
  - Generic court mentions and "(supra)" back-references are not labelled.
  - Addresses split into ORG + GPE parts, e.g. "HDFC Bank, Fort, Mumbai".

  If your application needs different conventions, fine-tune further.
- **Weakest types.** PRECEDENT, ORG and GPE (F1 0.75–0.77) are the weakest. Many PRECEDENT misses are boundary disagreements: the gold spans sometimes include page headers or truncated citations.
- **Gold-label noise.** Some reference annotations in InLegalNER are themselves noisy, so a perfect model would not reach 1.0.
- **Near-duplicates in the source.** The original InLegalNER release contains 5 near-duplicate texts between train and dev/test. We kept the official splits unchanged.
- **Not legal advice.** Use extracted entities as an index or triage aid, with human review for anything consequential.

## Built with Adaption

- **Adaptive Data.** We labelled 12,000+ raw Supreme Court and High Court passages and preambles (AWS Open Data, CC-BY-4.0) under two written **Blueprints**:
  - **One for judgment text:** the type definitions, a convention policy and 16 InLegalNER-train few-shot examples.
  - **One for preambles:** five types, the InLegalNER preamble conventions and 8 few-shots.
- **AutoScientist.** Hyperparameter search and LoRA training for every run in the ablation. The adapters were exported and merged with verified non-zero weight deltas.
- **Visualize.** We charted the results and the dataset with Adaption Visualize. It answers chart requests in plain language over datasets uploaded to the platform: we uploaded the per-type test scores and an entity-count table, both in [`release/visualize/`](https://github.com/pavanailabs/nyaya-extract/tree/main/release/visualize).
  - **Test F1 by entity type, four models.** The released model leads on every type. The Adaptive-Data-only model (e) beats both baselines on 12 of 14 types; it loses on LAWYER and, narrowly, CASE_NUMBER.

    ![Test F1 by entity type and model (Adaption Visualize)](https://huggingface.co/pbasheerabad/nyaya-extract-qwen3.5-4b/resolve/main/visualize/01_test_f1_by_type.png)
  - **Judgment sentences vs preambles, before and after the preamble Blueprint.** With the judgment Blueprint only, (e) gets within 0.11 of the expert-trained model on judgment text but scores near the baselines on preambles. Adding the preamble Blueprint's labels (f-strict) lifts preambles from 0.18 to 0.85 and leaves judgment text unchanged.

    ![F1 on judgments vs preambles (Adaption Visualize)](https://huggingface.co/pbasheerabad/nyaya-extract-qwen3.5-4b/resolve/main/visualize/02_judgment_vs_preamble.png)
  - **What the Adaption-built dataset contains.** 48,438 unique entities across the 14 types, in `adaptive_only` and `adaptive_preambles`: Adaptive Data labels, plus the 292 preambles labelled from official records. (The two consensus configs are filtered subsets of `adaptive_only`, so they are not counted again.) The preamble config supplies most of the LAWYER, PETITIONER and RESPONDENT labels.

    ![Entities in the Adaption-built dataset (Adaption Visualize)](https://huggingface.co/pbasheerabad/nyaya-extract-qwen3.5-4b/resolve/main/visualize/03_dataset_entities_by_type.png)
- **Reproducibility.** Every Adaption API call is logged in [`runs/adaption_log.public.jsonl`](https://github.com/pavanailabs/nyaya-extract/blob/main/runs/adaption_log.public.jsonl) (pre-signed upload URLs redacted). Code: [github.com/pavanailabs/nyaya-extract](https://github.com/pavanailabs/nyaya-extract).

## Citation and attribution

- **InLegalNER:** P. Kalamkar, A. Agarwal, A. Tiwari, S. Gupta, S. Karn, V. Raghavan. *Named Entity Recognition in Indian court judgments.* NLLP Workshop, EMNLP 2022. Dataset licence: MIT.
- **Judgment text:** Indian Supreme Court and High Court Judgments, AWS Open Data Registry, maintained by Dattam Labs, CC-BY-4.0.
- **Base model:** Qwen3.5-4B, Apache-2.0.
