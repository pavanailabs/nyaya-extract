# Nyaya-Extract: submission summary

**One line:** a 4B open-weights model that turns Indian court judgments into structured legal entities as strict JSON. It scores 0.887 F1 on an expert-labelled, time-split public test set, against 0.298 for its untuned base and 0.412 for a 100× larger model. Trained on Adaption's Adaptive Data labels (plus 292 case headers labelled from official court records), with no expert-labelled training rows, the same 4B model scores 0.791, almost double the 397B model.

| | |
|---|---|
| Model | https://huggingface.co/pbasheerabad/nyaya-extract-qwen3.5-4b · https://www.kaggle.com/models/pavanbasheerabad/nyaya-extract |
| Dataset | https://huggingface.co/datasets/pbasheerabad/nyaya-extract-silver-legal-ner · https://www.kaggle.com/datasets/pavanbasheerabad/nyaya-extract-silver-legal-ner |
| Reproduce on a free Kaggle GPU | https://www.kaggle.com/code/pavanbasheerabad/nyaya-extract-reproduce-the-headline-result |
| Code | https://github.com/pavanailabs/nyaya-extract |
| 3-minute video | https://www.linkedin.com/posts/pavan-b-070b01455_adaptiveintelligence-adaption-legalai-ugcPost-7537212591253946369-xEz8/ |

## 1. Measurable improvement over baseline

- **Test set.** InLegalNER (Kalamkar et al., NLLP 2022). It is expert-annotated and **time-split**: its test judgments are later than the released model's training judgments. It has 4,501 rows from 2,028 judgments across the Supreme Court, High Courts and district courts.
  - We did not build this test set, and anyone can download it.
- **Metric.** Strict micro-F1 over (type, normalised span) pairs. We also report JSON validity and the rate of invented spans.

| Test micro-F1 | |
|---|---|
| Qwen3.5-4B, untuned, same prompt | 0.298 (0.285–0.311) |
| Qwen3.5-397B, zero-shot with type definitions | 0.412 (0.398–0.428) |
| **Nyaya-Extract-4B** | **0.887 (0.878–0.894)** |

- **Baseline note:** the untuned 4B is given the same prompt as the fine-tune. With type definitions added, it scores 0.366; that result ships in `results/`.
- **Gain over the untuned base:** +0.588, from a paired bootstrap that resamples whole judgments (CI +0.572 to +0.604).
- **Output quality:** valid JSON 99.9%. Only 0.05% of extracted spans are absent from the input.
- **Independently reproduced** from the hosted weights on a Kaggle T4: 0.903 against 0.901 on the same 500-row subset. 492 of 500 outputs are byte-identical.
- **Selection on dev only.** The model was chosen on dev, and every selection rule was timestamped in `DECISIONS.md` before the result it depended on.

## 2. Quality and originality of the adapted dataset

- **Raw material is original.** It comes from Supreme Court judgments (2005–2016) and High Court judgments (the corpus's 2012–2016 partitions) in the AWS Open Data corpus (CC-BY-4.0), not from an existing NER dataset.
- **Labelling.** Adaption's Adaptive Data labelled it under two written Blueprints:
  - **for judgment text:** type definitions, a convention policy and 16 few-shot examples;
  - **for case headers (preambles):** InLegalNER's five preamble types and conventions, with 8 few-shots.
- **Quality gates:**
  - every span must appear verbatim in the input;
  - the JSON must match the schema;
  - MinHash near-duplicates of dev and test are removed (0 found);
  - empty rows are capped;
  - optionally, two annotators must agree exactly.
- **Released:** 12,306 unique rows and 48,438 entities, in four configs with documented provenance. Two of the configs are stricter consensus subsets.
- **Ablation (e), with Adaptive Data labels only.** There is no expert-labelled training set and no InLegalNER-trained model in the loop; the human labels involved are 16 Blueprint few-shots, 200 InLegalNER rows (100 dev, 100 train) used only to pilot the Blueprint, and 292 case headers from official records.
  - It scores **0.513** on test: +0.215 over the base and **+0.101 over the 397B model**.
  - On judgment sentences, it closes about three quarters of the gap to the expert-trained model.
- **Ablation (f), a preamble Blueprint.** We diagnosed why (e) failed on preambles and fixed it with Adaption, under a pre-registered plan.
  - The preamble Blueprint raised Adaptive Data's own label quality on held-out train preambles from **0.198 (15 preambles) to 0.750 F1 (100 others)**, and LAWYER from 0 to 0.906.
  - **Retrained on (e)'s data plus the preambles labelled this way** (pre-registered; f-strict numbers, see the correction below):
    - test preamble F1 went from 0.183 to **0.847**: +0.664, paired CI +0.638 to +0.688;
    - judgment sentences were unchanged, as the pre-registered guardrail required;
    - overall test F1 is **0.791**, closing 84% of the gap between the untuned base and the expert-trained model;
    - **+0.379 over the 397B model**.
  - Human labels involved are disclosed in full:
    - the 24 Blueprint few-shots;
    - pilots used only to choose Blueprints: 100 dev and 100 train rows for judgments, and up to 300 train preambles;
    - 292 preambles from official court records.
  - **A correction we found ourselves.** 264 of (f)'s High Court training rows (309 across the released dataset) were decided in 2017 or later, despite coming from 2012–2016 corpus partitions.
    - A leak check found no test documents in the training data.
    - The run with them, (f), scored 0.797 overall and 0.868 on preambles.
    - A pre-registered retrain without them (f-strict) scores 0.791 and 0.847. That is slightly lower, and both difference CIs lie below 0, so the numbers above are the f-strict ones.
    - The released model is unaffected.
- **Honesty about limits.** Adding Adaption data on top of the 11k expert rows did **not** measurably improve dev F1. Our control run (a′) showed that an earlier apparent gain came from an extra epoch, and we retracted it publicly in `DECISIONS.md` and the model card.

## 3. Real-world applicability and impact

- **The problem.** India's courts publish millions of judgments as unstructured PDFs. Search, citation graphs, case-law analytics and legal-aid triage all first need to know who the parties are, who decided the case, which statutes and sections applied, and which precedents were cited.
- **What Nyaya-Extract does.** It answers those questions with a 4B model that runs on one consumer GPU or a laptop (MLX). Its strict-JSON output plugs straight into pipelines.
- **What it extracts.** 14 entity types following the InLegalNER guidelines: parties, judges, lawyers, courts, statutes, provisions, precedents, case numbers, dates, organisations, places and witnesses.

## 4. Use of Adaptive Data, AutoScientist and Visualize

- **Adaptive Data.** Labelled 12,471 raw passages and preambles, plus 300 InLegalNER pilot rows, under two Blueprints, one for judgment text and one for preambles, at about 130 credits in total. Every call is logged in `runs/adaption_log.public.jsonl`.
- **AutoScientist.** Hyperparameter search plus fixed-hyperparameter control runs, LoRA training for all 8 ablation runs, and adapter export.
- **Visualize.** Charts of test F1 by entity type for four models, judgment vs preamble performance before and after the preamble Blueprint, and the composition of the dataset. They are in the model card.

## 5. Open release quality

- **Hugging Face and Kaggle:** merged weights plus the LoRA adapter, and the dataset with its card. The Hugging Face repo also holds the adapters of the Adaptive-Data-only ablations.
- **Reproducibility:** a Kaggle notebook reruns the hosted weights on a 500-row test subset (0.903, against our 0.901), and recomputes the full-test table from the released predictions.
- **Model card:** usage code, per-type results, the ablation table with a retraction, limitations, and attribution.
- **Licences:** Apache-2.0 for the model, CC-BY-4.0 for the data, MIT for the code.
