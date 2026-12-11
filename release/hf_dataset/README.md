---
license: cc-by-4.0
language:
- en
task_categories:
- token-classification
- text-generation
tags:
- legal
- indian-law
- named-entity-recognition
- silver-labels
- adaption
size_categories:
- 10K<n<100K
configs:
- config_name: adaptive_only
  data_files: data/adaptive_only.jsonl
- config_name: sc_consensus
  data_files: data/sc_consensus.jsonl
- config_name: hc_consensus
  data_files: data/hc_consensus.jsonl
- config_name: adaptive_preambles
  data_files: data/adaptive_preambles.jsonl
---

# Nyaya-Extract silver data: Indian judgment passages labelled with Adaption Adaptive Data

These are **silver-labelled** (machine-labelled, not expert-annotated) legal entities over passages and preambles from **Indian Supreme Court and High Court judgments** (Supreme Court 2005–2016; High Court sampled from the corpus's 2012–2016 partitions, see the date note below). They were built for [Nyaya-Extract-4B](https://huggingface.co/pbasheerabad/nyaya-extract-qwen3.5-4b) with Adaption's **Adaptive Data**. The labels follow the 14-type InLegalNER scheme and are stored as spans copied word for word from the passage.

| Config | Rows | Entities | Who labelled it |
|---|---|---|---|
| `adaptive_only` | 11,265 | 39,443 | Adaptive Data alone (judgment passages), plus 292 Supreme Court preambles labelled from official court metadata |
| `sc_consensus` | 2,222 | 5,283 | Supreme Court passages where Adaptive Data and a second model agree exactly, plus the 292 metadata-labelled preambles |
| `hc_consensus` | 2,120 | 4,688 | High Court passages where Adaptive Data and a second model agree exactly |
| `adaptive_preambles` | 1,041 | 8,995 | Adaptive Data alone, under a second Blueprint written for preambles: High Court case headers with COURT, PETITIONER, RESPONDENT, JUDGE and LAWYER |

The configs overlap: `sc_consensus` and `hc_consensus` are filtered subsets of `adaptive_only`, with identical labels. The unique data is `adaptive_only` + `adaptive_preambles`: **12,306 rows and 48,438 entities**.

## How it was built

1. **Source text.** Judgment PDFs come from the AWS Open Data Registry (Dattam Labs, **CC-BY-4.0**). The Supreme Court sample covers 2005–2016, 480 judgments. The High Court sample was drawn from the corpus's 2012–2016 partitions. The released passages come from 768 judgments across 23 High Courts. The 1,041 preambles come from 4,790 sampled PDFs, which include some of the same judgments.
   - ⚠️ **Partition year is not decision year.** We first described all of this as pre-2017 judgments, and that was wrong for some High Court rows. The decision date in each High Court id shows that **309 rows were decided in 2017 or later**:
     - 150 in `adaptive_preambles`;
     - 114 in `adaptive_only`;
     - 45 in `hc_consensus`.

     Every row carries `decided_2017_or_later`, so you can drop them. Supreme Court rows are all 2005–2016.
   - **Leak check.** We checked these rows against InLegalNER dev and test. MinHash found no near-duplicates. Every word 8-gram overlap we inspected is shared boilerplate, such as court header templates, statutory text and frequently quoted precedent. No test document appears in the data. See `DECISIONS.md`, 2026-12-11 15:36, in the model repository.
   - Text is extracted with PyMuPDF. Page furniture is removed: margin letters, running heads, repeated headers and page numbers.
   - The text is then split into passages of 120–600 characters.
   - For High Court documents, passages containing cues for weak entity types (banks, departments, villages, case numbers and similar) are favoured, up to 70% per document. These cues are used only to choose passages, never as labels.
2. **Labelling with Adaptive Data.** Labels are produced by Adaptive Data under a written **Blueprint**:
   - the 14 type definitions;
   - a convention policy, for example: spans are copied verbatim; generic "the court" and "(supra)" are not labelled; DATE means calendar dates only; lawyers are labelled only in preambles;
   - 16 few-shot examples from InLegalNER **train**.

   Prompt rephrasing, deduplication and reasoning traces were turned off, and output length was set to minimal. Before the full run, this Blueprint was piloted on 100 InLegalNER dev rows and 100 train rows, and revised once between the two pilots. Pilot rows are not in this dataset.

   **Preambles (`adaptive_preambles`) use a second Blueprint.** InLegalNER labels only five types in preambles: COURT, PETITIONER, RESPONDENT, JUDGE and LAWYER. The judgment Blueprint did not follow that convention: it scored F1 0.198 on 15 InLegalNER-train preambles, and 0 on LAWYER. The preamble Blueprint:
   - labels only those five types;
   - does not label dates, case numbers, places, statutes or parentage;
   - strips honorifics ("Mr.", "Shri") and "& Ors." tails;
   - carries 8 InLegalNER-train preambles as few-shots.

   On 100 other InLegalNER-train preambles it scored **F1 0.750**, with LAWYER at 0.906, before any training. It was frozen at that point.
3. **Verification.** Rows are dropped for invalid JSON, unknown types, or a span not found verbatim in the passage. Preamble rows are also dropped if a party appears to be in the wrong role when checked against the official metadata. Rejection rates:
   - Supreme Court: 16 of 5,668 rows.
   - High Court: 75 of 5,396 rows.
   - High Court preambles: rows are also dropped unless both a PETITIONER and a RESPONDENT are found, and any type outside the five is removed. 1,041 of 1,337 labelled preambles were kept (78%).
4. **Preambles labelled from official records.** Supreme Court preambles were parsed structurally:
   - PETITIONER is the text before "v.", RESPONDENT the text after it, and JUDGE comes from the bench brackets.
   - A preamble was kept only if its parties and a judge fuzzy-match the court's official metadata (292 of 480 kept).
5. **Consensus (configs `*_consensus` only).** A passage is kept only if Adaptive Data and a second annotator produce exactly the same multiset of entities. The agreement rate was 41% for Supreme Court passages and 50% for High Court passages; see `reports/`. ⚠️ The second annotator was a Qwen3.5-4B model fine-tuned on InLegalNER train: run (a) for Supreme Court, and the released model (c) for High Court, so these configs are **partly distilled from InLegalNER**. Use `adaptive_only` if you need labels with no InLegalNER-trained model involved.
6. **Decontamination.** Every row was checked against InLegalNER dev and test with MinHash LSH (word 5-grams, Jaccard threshold 0.5). **0 near-duplicates** were found.
7. **Balancing.** Rows with no entities were downsampled to about 20%, matching InLegalNER train. Rows on which both annotators found nothing are easy to agree on, so without this they were overrepresented.

## Row format

```json
{"id": "S_2005_2_1057_1070#p24", "doc": "...", "year": 2005, "source": "judgment",
 "text": "Aruneshwar Gupta submitted that ...",
 "entities": [{"type": "OTHER_PERSON", "text": "Aruneshwar Gupta"}, ...],
 "label_source": "consensus_adaptive_data+run_a",
 "meta": {"petitioner": "...", "respondent": "...", "judge": "...", "decision_date": "..."}}
```

Entities are listed in order of appearance, with repeats. Offsets are not stored; recover them with `text.find(span)`.
`label_source` is `adaptive_data`, `adaptive_data_preamble_v1`, `official_metadata` or `consensus_adaptive_data+<annotator 2>`.
`decided_2017_or_later` is true for High Court rows whose decision date is 2017 or later (see above).

## What it is good for, and what it is not

- **Good for:**
  - Pre-training or augmenting Indian legal NER and extraction models on Supreme Court and High Court text that InLegalNER does not contain.
  - Studying how silver labels compare with expert labels. Our ablation, reported in the model card, shows:
    - Adding the consensus configs to InLegalNER train gave **no measurable gain** on InLegalNER dev at equal hyperparameters.
    - `adaptive_only` alone, used to fine-tune Qwen3.5-4B, reaches 0.513 micro-F1 on InLegalNER test, against 0.298 untuned and 0.412 for Qwen3.5-397B zero-shot. On judgment sentences it scores 0.760, against 0.869 for the expert-trained model. Preambles remain weak (0.183), because this config has few preamble labels.
    - `adaptive_only` + `adaptive_preambles` (ablation (f)) reaches 0.797 on test, and 0.868 on preambles. Without the rows decided in 2017 or later (ablation f-strict), it reaches 0.791 overall and 0.847 on preambles, against 0.412 for the 397B model. We quote the f-strict numbers.
- **Not for:** evaluation. These are silver labels. Use the expert-annotated InLegalNER dev and test splits to measure models.
- **Known label biases:**
  - **Consensus filtering favours easy rows.** LAWYER, PETITIONER, RESPONDENT, ORG, OTHER_PERSON and WITNESS had the lowest agreement, so they are underrepresented in the consensus configs (see `reports/`).
  - **`adaptive_preambles` has no empty rows, and no DATE or CASE_NUMBER labels.** This follows the InLegalNER preamble convention, by design.
  - **LAWYER conventions differ.** Adaptive Data sometimes labels LAWYER inside judgment passages, whereas InLegalNER labels lawyers only in preambles.

## Personal data

These passages come from public court judgments and contain the names of parties, witnesses, lawyers and judges as published by the courts. No further anonymisation was applied. If you find a passage that identifies someone who should have been anonymised (for example a victim in a sexual-offence case), please open a discussion on this repository and it will be removed.

## Licence and attribution

- **Licence:** CC-BY-4.0, which covers the passages and the labels.
- **Judgment text:** Indian Supreme Court Judgments and Indian High Court Judgments, AWS Open Data Registry, maintained by Dattam Labs, CC-BY-4.0.
- **Label scheme and few-shot examples:** InLegalNER (Kalamkar et al., NLLP 2022), MIT. InLegalNER is **not** redistributed in this Hugging Face dataset. The Kaggle copy adds a `reproduce/` folder with the converted InLegalNER test split (MIT, attributed in `LICENSE-InLegalNER.txt`), so the Kaggle reproduce notebook can run without a gated download. Get it from [opennyaiorg/InLegalNER](https://huggingface.co/datasets/opennyaiorg/InLegalNER).
