# Nyaya-Extract

**Indian court judgment text in, legal entities out as strict JSON.** Nyaya-Extract is a Qwen3.5-4B fine-tune built with [Adaption](https://adaption.ai): Adaptive Data for the dataset, AutoScientist for training. It was built for the Adaption × HackCulture Adaptive Intelligence Challenge.

| Strict micro-F1, InLegalNER **test** set (4,501 rows, expert-labelled, time-split) | |
|---|---|
| Qwen3.5-4B, untuned | 0.298 |
| Qwen3.5-397B, zero-shot with type definitions | 0.412 |
| **Nyaya-Extract-4B** | **0.887** (95% CI 0.878–0.894) |
| Ablation (f-strict): the same 4B model trained on Adaptive Data labels only (plus 292 headers from official records) | 0.791 (95% CI 0.779–0.801) |

- **Watch the 3-minute video:** [LinkedIn post](https://www.linkedin.com/posts/pavan-b-070b01455_adaptiveintelligence-adaption-legalai-ugcPost-7537212591253946369-xEz8/)
- **Model:** [huggingface.co/pbasheerabad/nyaya-extract-qwen3.5-4b](https://huggingface.co/pbasheerabad/nyaya-extract-qwen3.5-4b) · Kaggle `pavanbasheerabad/nyaya-extract`
- **Data:** [huggingface.co/datasets/pbasheerabad/nyaya-extract-silver-legal-ner](https://huggingface.co/datasets/pbasheerabad/nyaya-extract-silver-legal-ner) · Kaggle `pavanbasheerabad/nyaya-extract-silver-legal-ner`
- **Reproduce on a Kaggle GPU:** [`kaggle/reproduce/reproduce.ipynb`](kaggle/reproduce/reproduce.ipynb)
- **Model card**, with the full results, ablation and limitations: [`release/hf_model/README.md`](release/hf_model/README.md)
- **Every model-selection decision, timestamped before its evidence:** [`runs/DECISIONS.md`](runs/DECISIONS.md)

## Pipeline

All steps are modules in `src/nyaya_extract/`. Run them with `uv run python -m nyaya_extract.<module>`. Adaption calls need `ADAPTION_API_KEY` in `.env` (see `.env.example`). Every call is logged to `runs/adaption_log.jsonl`; a redacted copy is committed.

| Step | Module | What it does |
|---|---|---|
| Evaluation data | `prepare_inlegalner` | Converts [InLegalNER](https://huggingface.co/datasets/opennyaiorg/InLegalNER) (MIT) from Label Studio format to `{text, entities}` gold rows. |
| Raw judgments | `fetch_judgments`, `fetch_hc` | Samples Supreme Court (2005–2016) and High Court (2012–2016 partitions; some decided later, flagged in the data) PDFs from AWS Open Data (CC-BY-4.0), cleans them and cuts them into passages. |
| Preamble labels | `preamble_labels` | Labels Supreme Court preambles structurally, keeping only those that match the official court metadata. |
| Adaptive Data | `adaptive_label` | Builds the Blueprint (type definitions, convention policy, 16 few-shots), uploads the passages and runs `datasets.adapt`. |
| Preamble Blueprint | `preamble_f` | Extracts High Court preambles, holds the preamble Blueprint (5 types, InLegalNER conventions, 8 few-shots), and runs the pilot gate and the label gates for ablation (f). |
| Quality gates | `verify`, `consensus`, `decontam`, `balance_empty` | Checks spans are verbatim and the JSON matches the schema, keeps rows where both annotators agree exactly, removes MinHash near-duplicates of dev/test, and caps empty rows. |
| Training | `build_sft`, `train` | Builds prompt/completion rows and launches an AutoScientist run (search, or fixed hyperparameters via `--hparams`). |
| Export | `merge_adapter` | Downloads the AutoScientist adapter and merges it into `Qwen/Qwen3.5-4B`. It asserts that the LoRA weights loaded and changed the model; see the note below. |
| Inference | `run_model` | Backends: `mlx` (Apple silicon), `hf` (transformers/CUDA) and `adaption` (hosted models). Resumable. |
| Scoring | `score`, `compare` | Strict micro- and macro-F1 over (type, normalised span), JSON validity, hallucinated-span rate, bootstrap CIs, and a paired document-level bootstrap for model-vs-model deltas. |
| Release | `make_subset`, `build_release`, `publish`, `redact_log` | Builds the 500-row reproduce subset, assembles the HF/Kaggle folders (refusing while cards contain TODOs) and uploads them (private by default). |

Tests: `uv run pytest`.

### A merge pitfall worth knowing

The AutoScientist adapter targets `model.language_model.layers.*`, the module layout of `Qwen3_5ForConditionalGeneration`. If you load the base model with `AutoModelForCausalLM`, which gives `Qwen3_5ForCausalLM`, PEFT warns about missing adapter keys and then **silently merges nothing**. `merge_adapter.py` avoids this by loading the class named in `config.architectures`. It also refuses to save unless `lora_B` is non-zero and a probe weight actually changed.

The *merged* checkpoint loads fine with `AutoModelForCausalLM`: 0 missing and 0 unexpected keys.

## Licences

- **Code:** MIT.
- **Model:** Apache-2.0, inherited from Qwen3.5-4B.
- **Silver dataset:** CC-BY-4.0, inherited from the judgment corpora.
- **InLegalNER:** MIT (Kalamkar et al., NLLP 2022). Its files are not committed here.
