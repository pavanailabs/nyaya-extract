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

**Test set.** InLegalNER is expert-annotated, and its test split is **time-split**: its judgments are later than the training judgments. It covers Supreme Court, High Court and district court judgments, and includes 441 preambles and 4,060 judgment sentences.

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

**Model selection.** The model was chosen on the InLegalNER **dev** split only. Test was scored after the choice was final. Every selection rule is timestamped in [`DECISIONS.md`](./DECISIONS.md), written before the result it depended on.

## Training

| | |
|---|---|
| **Base model** | Qwen/Qwen3.5-4B (Apache-2.0) |
| **Method** | LoRA, instruction SFT with loss on completions only, via **Adaption AutoScientist**. AutoScientist searched hyperparameters over 2 iterations; platform win-rate 0.609. |
| **Hyperparameters chosen** | 4 epochs, lr 1e-4, cosine schedule (min ratio 0.1), warmup 0.1, LoRA r = 32, α = 64, dropout 0, all attention and MLP projections |
| **Training data** | 13,217 rows: InLegalNER train (10,995 rows, MIT) plus 2,222 rows of Supreme Court passages built with Adaption Adaptive Data (see the dataset card) |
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

**How to read this honestly:**
- **(c) vs (a).** (c) beats (a) by +0.013 on dev (paired CI +0.006 to +0.020). The control run (a′) uses InLegalNER alone with (c)'s exact hyperparameters, and it scores the same as (c): Δ = +0.0001, CI −0.005 to +0.005. So that gain came from the 4th epoch, not from the added data.
- **(d) vs (c).** Adding High Court passages is also a statistical tie with (c): Δ = +0.002, CI −0.010 to +0.007. It is directionally better on district-court text and on organisations, precedents and statutes, but none of these differences is significant.
- **Takeaway.** With 11k expert-labelled rows already in training, InLegalNER dev is near the ceiling its own label noise allows. Extra silver data does not move it.
- **(e) asks the opposite question.** How far does Adaption's Adaptive Data alone take the base model, with no expert-labelled training set at all? This test was pre-registered in `DECISIONS.md` before launch. On test:

| Test micro-F1 | all (4,501) | judgment sentences (4,060) | preambles (441) |
|---|---|---|---|
| Qwen3.5-4B, untuned | 0.298 | 0.389 | 0.165 |
| Qwen3.5-397B, zero-shot with type definitions | 0.412 | 0.583 | 0.126 |
| **(e) Adaptive Data labels only** | **0.513** (0.493–0.535) | **0.760** | 0.183 |
| (c) released model, expert data | 0.887 | 0.869 | 0.920 |

- **Against both baselines:** with no expert-labelled training rows (only the 16 Blueprint few-shots), (e) beats the untuned base by **+0.215** (paired CI +0.196 to +0.232) and the 100× larger 397B model by **+0.101** (CI +0.089 to +0.113).
- **On judgment sentences:** (e) closes about three quarters of the gap between the untuned model and the expert-trained one.
- **Where it fails is preambles.** (e)'s only preamble labels were 292 Supreme Court preambles labelled from official records, which cover parties and judges only. Adaptive Data's own preamble labels were too noisy to use: F1 about 0.19 in our pilot. So (e) never learned the dense LAWYER, CASE_NUMBER and COURT conventions of InLegalNER preambles.
- **Next step:** a Blueprint specialised for preambles is the obvious next improvement.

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

- **Adaptive Data.** We labelled 11,000+ raw Supreme Court and High Court passages (AWS Open Data, CC-BY-4.0) under a written **Blueprint**. The Blueprint holds the type definitions, a convention policy and 16 InLegalNER-train few-shot examples.
- **AutoScientist.** Hyperparameter search and LoRA training for every run in the ablation. The adapters were exported and merged with verified non-zero weight deltas.
- **Visualize.** We charted the results and the dataset with Adaption Visualize. It answers chart requests in plain language over datasets uploaded to the platform: we uploaded the per-type test scores and an entity-count table, both in [`release/visualize/`](https://github.com/pavanailabs/nyaya-extract/tree/main/release/visualize).
  - **Test F1 by entity type, four models.** The released model leads on every type. The Adaptive-Data-only model (e) beats both baselines on 12 of 14 types; it loses on LAWYER and, narrowly, CASE_NUMBER.

    ![Test F1 by entity type and model (Adaption Visualize)](https://huggingface.co/pbasheerabad/nyaya-extract-qwen3.5-4b/resolve/main/visualize/01_test_f1_by_type.png)
  - **Judgment sentences vs preambles.** Adaptive Data alone gets within 0.11 of the expert-trained model on judgment text, but scores near the baselines on preambles. That gap is what ablation (f) targets.

    ![F1 on judgments vs preambles (Adaption Visualize)](https://huggingface.co/pbasheerabad/nyaya-extract-qwen3.5-4b/resolve/main/visualize/02_judgment_vs_preamble.png)
  - **What the Adaption-built dataset contains.** 49,414 entities across the 14 types. 80% of them are in `adaptive_only`, the config labelled by Adaptive Data alone.

    ![Entities in the Adaption-built dataset (Adaption Visualize)](https://huggingface.co/pbasheerabad/nyaya-extract-qwen3.5-4b/resolve/main/visualize/03_dataset_entities_by_type.png)
- **Reproducibility.** Every Adaption API call is logged in [`runs/adaption_log.public.jsonl`](https://github.com/pavanailabs/nyaya-extract/blob/main/runs/adaption_log.public.jsonl) (pre-signed upload URLs redacted). Code: [github.com/pavanailabs/nyaya-extract](https://github.com/pavanailabs/nyaya-extract).

## Citation and attribution

- **InLegalNER:** P. Kalamkar, A. Agarwal, A. Tiwari, S. Gupta, S. Karn, V. Raghavan. *Named Entity Recognition in Indian court judgments.* NLLP Workshop, EMNLP 2022. Dataset licence: MIT.
- **Judgment text:** Indian Supreme Court and High Court Judgments, AWS Open Data Registry, maintained by Dattam Labs, CC-BY-4.0.
- **Base model:** Qwen3.5-4B, Apache-2.0.
