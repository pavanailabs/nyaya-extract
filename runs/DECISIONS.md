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

## 2026-12-11 13:04: pre-registered ablation (f), a Blueprint for preambles, written before any (f) Adaption call


### Why: what went wrong with (e) on preambles

The diagnosis below uses **dev and train only**.

**Disclosure:** (e)'s test preamble F1, 0.183, was already published on 2026-12-11 at 00:05, and its pattern by type was seen while drafting. The design rests on the dev numbers below, which show the same pattern. Test was scored for (e) and is not used to tune anything in (f).

| Evidence (dev / train) | Number |
|---|---|
| (e) **dev** preamble micro-F1 (125 rows) | 0.254: precision 0.20, recall 0.34 |
| (e) dev preamble F1 by type | LAWYER 0.191 (589 of the 1,385 dev preamble mentions), RESPONDENT 0.346, COURT 0.506, PETITIONER 0.543, JUDGE 0.634 |
| InLegalNER **train** preambles (1,500): types labelled | **only** RESPONDENT, LAWYER, PETITIONER, JUDGE, COURT |
| Adaptive Data pilot on 15 **train** preambles (current Blueprint) | F1 0.198. It labels DATE, GPE, CASE_NUMBER, PROVISION and parents' names, which preambles never annotate. LAWYER recall 0. |
| Preamble training labels in (e) | 292 SCR headers: parties and judges only, with no LAWYER, no COURT and no High Court rows |

**Diagnosis.** Two causes, both fixable without expert training labels:
- **Convention mismatch.** One Blueprint covered judgment sentences and preambles, which hurt precision: it labelled every type in preambles, where only five apply.
- **Coverage gap.** (e) had no High Court preambles and no LAWYER labels at all, which hurt recall.

### (f): definition

1. **Raw text, original and openly licensed: High Court only.**
   - Source: the High Court PDFs (2012–2016) from the AWS Open Data corpus (CC-BY-4.0).
   - The preamble is the text before the first JUDGMENT/ORDER heading (the `_HEAD_END` rule in `fetch_hc.py`). Running page headers are removed, but line breaks are kept, as in InLegalNER preambles.
   - English only. 200–3,000 characters, at most 1 preamble per judgment. Some test preambles are longer than 3,000 characters; this limit is accepted.
   - **Size check, made before this draft and without any labels:** on 600 of the 3,170 PDFs already downloaded, 152 give a usable preamble. That projects to about 800. The rest are garbled font encodings or one-page order sheets.
   - Target: **1,500.** If the existing PDFs give fewer than 1,200, sample more High Court PDFs from the same corpus and years with a new seed (`fetch_hc --seed 29`), capped at 2 hours of downloading. The count actually reached is recorded.
   - **No Supreme Court PDFs.** Their preambles overlap the 292 SCR rows already in (e), which would put the same text into training twice with conflicting labels.
   - Decontaminate against InLegalNER dev and test with `decontam.py`, as for (e).
2. **Blueprint `preamble-v1`.** Separate from the judgment Blueprint; it is used only on preamble rows.
   - The **5 preamble types** only: COURT, PETITIONER, RESPONDENT, JUDGE, LAWYER. It explicitly says not to label dates, case numbers, places, statutes or provisions, or parents' and guardians' names ("S/o …").
   - LAWYER: every counsel name in the "For the Petitioner / Respondent", "Advocate" and "Counsel" blocks, one entity per name, **without** honorifics (Mr., Ms., Sh., Smt., Adv.).
   - COURT: the full court name as written, e.g. "High Court Of Kerala At Ernakulam".
   - PETITIONER / RESPONDENT: each named party, without "& Ors." / "and another", and without address or parentage.
   - JUDGE: bench names, without "Hon'ble", "Justice" or "J.".
   - Few-shots: **8 InLegalNER-train preambles**, seeded random choice, each under 1,500 characters.
3. **Deterministic gates** (code only, no model):
   - `verify.check`: every span appears verbatim in the input, and the JSON is valid.
   - Drop any entity whose type is not one of the 5.
   - Drop a row with no PETITIONER or no RESPONDENT, which almost always means a garbled header.

   These gates are fixed now and applied the same way in the pilot and the full run.
4. **Pilot gate.** This step is the only one allowed to iterate.
   - Run Adaptive Data with `preamble-v1` on **100 InLegalNER-train preambles**: seed 13, disjoint from the 8 few-shots, never dev or test.
   - Pilot F1 is computed on **all 100 rows**. A row the gates drop counts as an empty prediction, so its gold entities are all misses. The keep rate is reported alongside.
   - **Go** if that micro-F1 is at least **0.60**.
   - Otherwise, at most **2 Blueprint revisions** (v2, v3), each re-piloted on a fresh, disjoint 100-row train sample, and logged here with its score.
   - If v3 is still below 0.60: **stop.** Report the pilot numbers, train nothing, and do not touch dev or test.
5. **Training data and run.**
   - (f) = (e)'s exact training set + the new gated High Court preamble rows. The 20% cap on empty rows is unchanged.
   - **Decision: the 292 partial-label SCR preambles stay in (f)**, so (f) − (e) is a clean add-only comparison.
     - **Known risk:** these rows teach that preambles have no LAWYER or COURT, which may hold LAWYER recall down.
     - If (f) misses its target on LAWYER, this is the first explanation to test, in a separate, separately pre-registered run.
   - Fixed hyperparameters `runs/fixed_hparams_c.json`, AutoScientist, 1 iteration. Same base, prompt and inference settings as (e).
   - **No InLegalNER-trained model touches any (f) label.**

### Human labels involved, fully disclosed

- **In the Blueprint prompt:** 16 InLegalNER-train few-shots for judgments (as in (e)) and 8 for preambles.
- **To choose the Blueprint version (pilot only, never trained on):** up to 300 InLegalNER-train preambles.
- **Conventions taken from InLegalNER's guidelines and train labels:** the 5-type rule for preambles, and no honorifics in LAWYER spans (0.03% of train LAWYER spans start with one).
- **None** of these rows is added to the (f) training data.

### Analysis plan: fixed now, reported whatever the outcome

- **Primary.** Test preamble slice (441 rows): F1(f) − F1(e), paired document-level bootstrap, 2,000 resamples, seed 0. **Success:** the 95% CI lies entirely above 0.
- **Secondary.**
  - Overall test micro-F1 of (f) against B1, B2 (397B) and (e), with paired CIs.
  - Preamble LAWYER F1.
- **Guardrail.** Test judgment slice F1(f) − F1(e). If the CI lies entirely below 0, report it as a regression next to the headline.
- **Order.** Score dev first and log it here. Then score test once.
  - (f) is an **ablation, not a release candidate.** The released model stays (c), so no selection depends on test.
- **Our prediction, written before any (f) data exists.**
  - Test preamble F1 between 0.45 and 0.70.
  - Overall test F1 between 0.55 and 0.62.
  - We'd be surprised by anything above 0.75 on preambles.

### Budget and kill criteria

- **Credits.** Run `--estimate` first. If the full labelling job is estimated above **150 credits**, halve the preamble count. Pilots cost about 2 to 5 credits each.
- **Time** (IST).
  - Pilot verdict by Dec 11, 20:00.
  - Labelling done by Dec 12, 12:00.
  - AutoScientist run done by Dec 12, 22:00.
  - Test scored by Dec 13, 12:00.
  - If any step misses its time by more than 12 hours, **drop (f)**. The cards report whatever stage was reached; the MVP release is unaffected.
- **Not allowed.** Changing the gates, the success criterion, the training mix or the 292-row decision after the pilot gate passes, or looking at dev or test predictions for (f) before training finishes.

## 2026-12-11 13:17: (f) pilot gate, Blueprint preamble-v1: **GO**
- 100 InLegalNER-train preambles (seed 13, disjoint from the 8 few-shots). Adaptive Data dataset `f1b95e91-8fb6-4124-b95b-630c718503c0`, 1 credit.
- Gated micro-F1 on all 100 rows: **0.750** (CI 0.688–0.811), against the gate of 0.60. Precision 0.789, recall 0.715. Keep rate 0.91. Ungated F1 0.770.
- By type: LAWYER 0.906, JUDGE 0.907, COURT 0.704, PETITIONER 0.693, RESPONDENT 0.630.
- For comparison, the judgment Blueprint scored 0.198 on train preambles.
- v1 is frozen. No revisions were needed. Next: extract High Court preambles and run the full labelling job.

## 2026-12-11 13:40: (f) data built and training launched
- **Raw High Court preambles:** 1,347 from 4,790 PDFs. 3,170 PDFs were already downloaded; the seed-29 top-up added 1,620 before it stopped on a network timeout.
  - That is above the 1,200 floor, below the 1,500 target. Decontamination dropped 0.
- **Labelling:** Adaptive Data with Blueprint preamble-v1, about 14 credits.
  - Datasets: `891d3dad-1931-4e44-88f0-943048a90839` (885 rows, 879 returned) and `047cd272-6024-441d-acec-b6a578a50681` (462 rows).
- **Gates:** 1,337 labelled, **1,041 kept** (78%).
  - Entities: LAWYER 2,761, RESPONDENT 2,196, PETITIONER 1,711, JUDGE 1,349, COURT 978.
- **Training set** `data/sft/f_adaptive_pre.jsonl`: 12,306 rows = (e)'s 11,265 + 1,041, as pre-registered.
  - Empty rows are 16.4%, under the 20% cap; no new empty rows were added.
- **AutoScientist experiment** `c7ce92f7-ea45-4168-97e9-2b1bdbd46f2c`: fixed hyperparameters, 1 iteration.

## 2026-12-11 14:30: (f) dev result, logged before test is scored
- AutoScientist `c7ce92f7`: succeeded, platform win rate 0.639. Merge verified (max |Δ| 3.7e-4).
- **Dev micro-F1: 0.822** (CI 0.803–0.841). (e) was 0.517.
  - f − e = +0.305, paired CI [+0.255, +0.351], 748 docs.
- **Dev preamble slice:** e 0.254 → **f 0.892**. Δ +0.638, paired CI [+0.576, +0.691].
  - By type: LAWYER 0.950, JUDGE 0.945, PETITIONER 0.896, COURT 0.889, RESPONDENT 0.760.
- **Dev judgment slice (guardrail):** e 0.770 → f 0.772. Δ +0.003, CI [−0.005, +0.010]. No regression.
- Valid JSON 100%, hallucinated spans 0.000.
- The test run is in progress. Nothing about (f) changes from here on.

## 2026-12-11 15:34: (f) test result, scored once, against the pre-registered plan
Full numbers: `runs/run_f/test_metrics.json`, `runs/compare_f_test.json` (paired document-level bootstrap, 2,000 resamples, seed 0).

- **Primary: test preamble slice (441 rows), f − e.** e 0.183 → **f 0.868**. Δ **+0.685**, CI [+0.662, +0.707]. **Criterion met:** the CI lies entirely above 0.
- **Guardrail: test judgment slice (4,060 rows), f − e.** 0.760 → 0.760. Δ −0.000, CI [−0.004, +0.004]. **No regression.**
- **Secondary.**
  - Overall test micro-F1 **0.797** (CI 0.786–0.806), macro 0.773, valid JSON 99.9%, hallucinated spans 0.08%.
  - f − B1 (untuned 4B): +0.498, CI [+0.482, +0.514].
  - f − B2 (397B, zero-shot with definitions): +0.384, CI [+0.365, +0.404].
  - f − e: +0.284, CI [+0.260, +0.308].
  - Preamble LAWYER F1: e 0.077 → **f 0.956**. Other preamble types: JUDGE 0.899, COURT 0.851, PETITIONER 0.828, RESPONDENT 0.786.
- **For context, not pre-registered:** f − c (the released model, trained on expert data) is −0.090 overall, CI [−0.101, −0.080]. On preambles it is −0.052, CI [−0.071, −0.032]; on judgments it is −0.110, CI [−0.120, −0.098]. **(c) remains the release.**
- **Against our written prediction, we were wrong, upwards.**
  - We predicted test preamble F1 of 0.45–0.70 and said anything above 0.75 would surprise us. It is 0.868.
  - We predicted overall F1 of 0.55–0.62. It is 0.797.
  - Dev had already shown 0.892 on preambles, so test agrees with dev. The prediction was set before any (f) data existed and was too conservative. The training preambles are from 2012–2016 High Court judgments; test is post-2017, and MinHash decontamination found 0 near-duplicates.
- **Human labels involved:** unchanged from the pre-registration. 16 + 8 InLegalNER-train few-shots in the two Blueprints, up to 300 train preambles used only to choose the Blueprint version, and the 292 Supreme Court preambles from official records carried over from (e). No InLegalNER training row is in (f)'s training data.

## 2026-12-11 15:36: Correction and pre-registered sensitivity check: High Court decision dates
**What we got wrong.**
- We sampled High Court judgments from the AWS corpus's `year=2012…2016` partitions and described them as "pre-2017 judgments".
- The partition year is not the decision year. The CNR ids carry the real decision date, and some judgments in those partitions were decided in 2017–2025.
- Rows decided in 2017 or later:
  - (f) preambles: **150 of 1,041** (14%).
  - `adaptive_only` / (e) judgment passages: **114 of 11,265** (1%).
  - `hc_consensus`: **45 of 2,120** (2%).
- Supreme Court rows are unaffected: their year comes from the SCR volume, 2005–2016.
- So the earlier claims that the training data "predates the InLegalNER test period" are wrong for those rows. The 15:34 entry above is also wrong to call the (f) preambles "2012–2016" judgments. The cards will be corrected.

**Leak check, done before this entry.** We checked (f), (e) and `hc_consensus` training rows against InLegalNER dev and test:
- **Word 8-gram overlap.** Every overlap we inspected is shared legal boilerplate, not a shared document:
  - the Gujarat High Court "For approval and signature" header template;
  - quotations of a frequently cited sentencing test;
  - the statutory text of Section 138 of the Negotiable Instruments Act.
- **Preamble party pairs.** One pair, "Ram Singh" v. "State of Madhya Pradesh", appears in both. The two are different cases, with a different bench, case number and text.
- **MinHash decontamination** (Jaccard ≥ 0.5) had already found 0 near-duplicates.

**Sensitivity check (f-strict), fixed now, before training.**
- **Training data.** (f)'s exact training set minus every row decided in 2017 or later, removing 150 preambles and 114 passages: `data/sft/f_strict_pre2017.jsonl`, 12,042 rows, 16.7% empty.
- **Training.** The same fixed hyperparameters (`runs/fixed_hparams_c.json`) and 1 AutoScientist iteration. Merge, then score dev, then test, all with the same scripts.
- **Reported whatever the outcome:**
  - test preamble F1(f-strict) − F1(e) and F1(f-strict) − F1(f);
  - overall test F1;
  - judgment slice F1(f-strict) − F1(e).
  All use paired document bootstrap, 2,000 resamples, seed 0.
- **Reading, fixed now.**
  - If f-strict's preamble CI against (e) is entirely above 0, the (f) conclusion does not depend on post-2017 rows.
  - The cards will quote **f-strict** as the headline Adaptive-Data-only number if it differs from (f) by more than its CI. Otherwise they quote (f) and give f-strict alongside.
- **Not a release candidate.** (c) stays the release.

## 2026-12-11 15:50: Timestamp fix
The two entries above were first headed 15:45 and 16:05; those were estimates. We changed them to the times of the commits that added them: 15:34 (`b5a2be3`) and 15:36 (`df89e8d`). The f-strict AutoScientist run was launched at 15:37 IST (10:07 UTC), after its pre-registration was committed.

## 2026-12-11 17:54: f-strict result, and which number the cards quote
AutoScientist `3eab7d15`: succeeded, platform win rate 0.610. Merge verified (max |Δ| 3.1e-4). Full numbers are in `runs/run_fs/{dev,test}_metrics.json` and `runs/compare_fs_test.json`.

- **Dev:** micro-F1 0.814. Preambles 0.867, judgments 0.776. (f) scored 0.822.
- **Test overall:** micro-F1 **0.791** (CI 0.779–0.801), macro 0.769. Valid JSON 99.9%, hallucinated spans 0.07%.
- **Test preambles, f-strict − e:** 0.183 → **0.847**. Δ **+0.664**, CI [+0.638, +0.688]. The CI lies entirely above 0, so **the (f) conclusion does not depend on rows decided in 2017 or later.**
- **Test judgments, f-strict − e:** 0.760 → 0.762. Δ +0.002, CI [−0.002, +0.006]. No regression.
- **f-strict − f:**
  - Overall: −0.006, CI [−0.012, −0.0004].
  - Preambles: −0.021, CI [−0.037, −0.008].
  - Both CIs lie below 0.
  - f-strict trained on 150 fewer preambles (891 instead of 1,041). This run cannot separate an effect of the decision dates from an effect of having less data.
- **Against the other models:**
  - f-strict − B1: +0.493, CI [+0.477, +0.508].
  - f-strict − B2: +0.379, CI [+0.360, +0.398].
  - f-strict − c: −0.096, CI [−0.107, −0.084].
- **Preamble F1 by type:** LAWYER 0.943, JUDGE 0.892, COURT 0.822, PETITIONER 0.814, RESPONDENT 0.738.
- **Which number the cards quote.** Under the rule written at 15:36, the f-strict − f difference is outside its CI. So **f-strict is the headline Adaptive-Data-only number**: 0.791 overall and 0.847 on preambles. (f) is reported alongside it.
- **Released adapters.** Decided now, after both test results: the LoRA adapters of (f) and f-strict are published in the model repository under `ablations/`, so the Adaptive-Data-only results can be checked. This is not a release decision; the released model stays (c).

## 2026-12-11 18:11: Corrections from an independent audit of the release documents
A separate reviewer checked every number and claim in the cards against the result files and the Adaption API log. Earlier entries are left as written; these corrections apply to them.

1. **Judgment-Blueprint pilots were not disclosed.**
   - The judgment Blueprint was first piloted on **100 InLegalNER dev rows**: `nyaya-pilot-dev100`, 07:38 UTC on Dec 10, F1 0.427.
   - Its convention rules were then extended before a second pilot on **100 InLegalNER train rows** (F1 0.402). The added rules cover generic references, COURT naming, "(supra)", DATE and LAWYER.
   - All later labelling used the revised Blueprint.
   - Using dev to choose a labelling policy is a selection step. It is allowed by our rules, but the 22:05 entry's statement "Human labels involved: only the 16 InLegalNER-train few-shots" left it out.
   - **Consequence.** (e), (f) and f-strict **dev** scores may be slightly optimistic. **Test** was never used for any labelling or Blueprint decision.
2. **The (e) pre-registration heading time was an estimate.** The 22:05 heading is 2 minutes later than the (e) launch in the API log: `autoscientist.create` at 16:32:53 UTC, which is 22:02:53 IST. The entry was written before any (e) result existed, but we can't show it was written before the launch. Git can't settle it either, because the first commit is at 23:34.
3. **Sign errors in two dev comparisons.** Neither changes a conclusion.
   - (21:40) d − c is **+0.002, CI [−0.007, +0.010]**, with p(d − c ≤ 0) ≈ 0.29. We had paired the d − c estimate with the c − d CI and p-value.
   - (22:00) c − a′ is **−0.0001, CI [−0.005, +0.005]**, not +0.0001.
4. **The 292 Supreme Court preambles from official records are in (e)'s, (f)'s and f-strict's training data.** They are labels taken from metadata, with no model involved. The cards had listed them under "not in training data", which was wrong.
5. **The dataset configs overlap.** `sc_consensus` and `hc_consensus` are filtered subsets of `adaptive_only`, with identical labels. The unique released data is **12,306 rows and 48,438 entities**, i.e. `adaptive_only` + `adaptive_preambles`. The earlier totals of 16,648 rows and 58,409 entities counted the overlaps twice.
