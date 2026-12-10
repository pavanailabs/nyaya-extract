# Model-selection decisions (recorded before the evidence they depend on)

Selection uses InLegalNER **dev** only (1,074 rows, paired document bootstrap, 748 docs). Test is scored once, after selection.

## 2026-12-10 ~18:30: rule for (c) vs (d)
Release (d) only if d − c on full dev has a 95% CI entirely above 0; otherwise release (c).

## 2026-12-10 21:40: result
- d − c = +0.002, 95% CI [−0.010, +0.007] (p(Δ≤0) = 0.71). **Tie**: by the rule, (c) stays the default.
- Directionally (d) is ahead on district/High Court judgments and on ORG, PRECEDENT, STATUTE, PETITIONER, but behind on RESPONDENT (−0.036) and CASE_NUMBER (−0.016). None of this is significant.

## 2026-12-10 21:42: tie-break, written before the control run (a') is scored on dev
(a') = InLegalNER train only, trained with exactly the fixed hyperparameters (c) and (d) used (`runs/fixed_hparams_c.json`).
- If c − a' has a 95% CI above 0: keep (c). The Adaption-built data's contribution is shown at equal hyperparameters.
- Else, if d − a' has a 95% CI above 0: release (d), because it is the model whose gain from Adaption-built data is demonstrated.
- Else: keep (c), and report that the gain over (a) is not separable from the training settings.

## 2026-12-10 22:00: control result, and a retraction
- (a') dev micro-F1 = 0.9066. c − a' = +0.0001, CI [−0.005, +0.005]. d − a' = +0.002, CI [−0.007, +0.010].
- **Retracted:** the earlier "(c) beats (a) by +0.024 (dev300) / +0.013 (full dev)" came entirely from the 4th training epoch, not from the Adaption-built data. At equal hyperparameters, the SC data (b) and the HC data add nothing measurable on InLegalNER dev.
- **Released model: (c)**, by the tie-break rule. It is statistically indistinguishable from (a') and (d).
- **Caveat on (b) and the HC data:** annotator 2 was a model trained on all of InLegalNER train, so that consensus data is partly distilled from InLegalNER. It must not be used for any "few or no human labels" claim, including the (b)-alone 0.602.

## 2026-12-10 22:05: pre-registered ablation (e), written before launch
- **(e)** = Adaptive Data labels only.
  - a1 predictions on the SC and HC judgment passages that pass `verify.check`.
  - Plus the 292 SC preambles labelled from official metadata (no model involved).
  - Empty rows capped at 20%. Fixed hyperparameters `runs/fixed_hparams_c.json`, 1 iteration.
- **Human labels involved:** only the 16 InLegalNER-train few-shots in the Blueprint (disclosed). No InLegalNER-trained model touches these labels.
- **Claim tested:** how far Adaption's Adaptive Data alone moves Qwen3.5-4B over the untuned baseline B1, on dev and on test.
- (e) is an ablation, not a release candidate, so scoring it on test is allowed.
- **Reported whatever the outcome**, including if it is below B1.

## 2026-12-10 23:00: results
- **(e) on dev:** micro-F1 0.517 (CI 0.479–0.556). Over B1 base: +0.215, paired CI [+0.183, +0.248], 748 docs. The test run is in progress.
- **Test, ablation rows, scored after selection was final:**
  - (a) 0.876 (0.868–0.883)
  - (b) 0.595 (0.576–0.617)
  - (c) 0.887 (0.878–0.894)

## 2026-12-11 00:05: pre-registered ablation (e), result
- **Test micro-F1:** 0.513 (0.493–0.535).
  - vs B1: +0.215, paired CI [+0.196, +0.232].
  - vs B2 (397B): +0.101, CI [+0.089, +0.113]. 2,028 docs.
- **By slice (reported separately per the plan):**
  - judgment 0.760 (B1 0.389, B2 0.583, c 0.869);
  - preamble 0.183 (B1 0.165, B2 0.126, c 0.920).
- **Interpretation:** the claim holds. Adaptive Data alone lifts the 4B model well above both baselines. The weakness is preambles, which had almost no preamble training labels.
