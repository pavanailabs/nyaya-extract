# Nyaya-Extract: 3-minute video, production script

This script is written so a person or a video-generation tool can build the video **only from real screens**. Each scene names:
- an asset from the list below (a file in this repository or a public page);
- exactly what to show of it;
- the on-screen text;
- the narration, word for word.

**Rules for whoever builds it:**
1. **Use only the listed assets**, plus plain title or text cards. No stock footage, no generated UI, and no screens of other products.
2. **Copy numbers exactly** as written in the narration and overlays. Every number is sourced in the [fact sheet](#fact-sheet) at the end. Don't round them differently or "improve" them.
3. **Don't show other Adaption app pages.** In particular, not the API-key, settings or location/weather widgets. The Adaption screenshots in `docs/video/screens/` are already cropped.
4. **Repository:** https://github.com/pavanailabs/nyaya-extract (branch `main`). Raw files are at `https://raw.githubusercontent.com/pavanailabs/nyaya-extract/main/<path>`.

| Spec | Value |
|---|---|
| Length | 3:00 (hard limit) |
| Frame | 1920×1080, 16:9, 30 fps |
| Voice | One calm narrator, about 140 words per minute. Indian English is fine. Pronounce "Nyaya" as NYAH-yah. |
| Captions | Burned-in captions of the narration, bottom third, sentence case |
| Music | Quiet, neutral bed at −24 LUFS under the voice. Nothing over the last 3 seconds. |
| Style | Light background (#FAFAFA), dark text. Highlight boxes in the Adaption pink (#E0409B) or blue (#1C7DB5). Slow pans and zooms (Ken Burns); no fast cuts. |

---

## Assets

| ID | What it shows | Source |
|---|---|---|
| **A1** | Two real inputs and the released model's unedited JSON outputs | `docs/video/demo_examples.md`, viewed on GitHub: https://github.com/pavanailabs/nyaya-extract/blob/main/docs/video/demo_examples.md |
| **A2** | Headline results table | Repo front page (`README.md`): https://github.com/pavanailabs/nyaya-extract |
| **A3** | Kaggle notebook that re-runs the public weights | https://www.kaggle.com/code/pavanbasheerabad/nyaya-extract-reproduce-the-headline-result. Show the "Same run as reported?" section: the lines "Nyaya-Extract-4B (this run, GPU)", "Nyaya-Extract-4B (reported, MLX)" and "GPU - MLX". |
| **A4** | Adaption app home: Adaptive Data, AutoScientist, Visualize | `docs/video/screens/adaption_home.png` |
| **A5** | Adaption dashboard: Data & AutoScientist runs | `docs/video/screens/adaption_runs_dashboard.png` |
| **A6** | AutoScientist run page for the f-strict model: win rate 39 → 61 | `docs/video/screens/adaption_autoscientist_f_strict.png` |
| **A7** | The preamble Blueprint text given to Adaptive Data | `src/nyaya_extract/preamble_f.py`, lines 31–52: https://github.com/pavanailabs/nyaya-extract/blob/main/src/nyaya_extract/preamble_f.py#L31-L52 |
| **A8** | Adaption Visualize: the chat prompt and the chart it drew | `docs/video/screens/adaption_visualize_chat.png` |
| **A9** | Visualize chart: judgment vs preamble F1, five models | `release/visualize/02_judgment_vs_preamble.png` |
| **A10** | Decision log: the retraction | `runs/DECISIONS.md`, lines 18–22: https://github.com/pavanailabs/nyaya-extract/blob/main/runs/DECISIONS.md?plain=1#L18-L22 |
| **A11** | Decision log: the self-found date correction | `runs/DECISIONS.md`, lines 186–196: https://github.com/pavanailabs/nyaya-extract/blob/main/runs/DECISIONS.md?plain=1#L186-L196 |
| **A12** | Hugging Face model page | https://huggingface.co/pbasheerabad/nyaya-extract-qwen3.5-4b |
| **A13** | Visualize chart: test F1 by entity type | `release/visualize/01_test_f1_by_type.png` (optional cutaway in scene 4) |

---

## Scenes

### Scene 1 · 0:00–0:15 · The problem
- **Visual:** a title card on the light background. Behind it, A1's first input block (the raw case header) at 30% opacity, panning slowly upward.
- **On-screen text:** **Nyaya-Extract**. Subtitle: *Indian court judgments → structured legal data*.
- **Narration (36 words):**
  > "India's courts publish millions of judgments as unstructured text. Before anyone can search them, build citation graphs or triage legal-aid cases, someone has to pull out who the parties are, who decided, and which laws applied."

### Scene 2 · 0:15–0:35 · What it does
- **Visual:** A1, example 1.
  - 0:15–0:24: show the **Input** block.
  - 0:24–0:35: scroll to the **Model output** block. As each JSON line appears, draw a pink box around the matching words in the input: the court, the two judges, "Estate Officer", "Ashwini" and the three lawyers.
- **On-screen text:** *14 entity types · strict JSON · every span copied from the input*.
- **Narration (48 words):**
  > "Nyaya-Extract is a four-billion-parameter open model, built with Adaption. Give it a case header or a judgment sentence, and it returns strict JSON for fourteen legal entity types: the court, judges, parties, lawyers, statutes, provisions, dates and more. Every span is copied word for word from the input."

### Scene 3 · 0:35–0:47 · Judgment sentences too
- **Visual:** A1, example 2. Show the sentence, then the four-line output. Highlight "sub-section (1) of Section 3" and "Relaxation Act, 2020".
- **On-screen text:** *Invented spans on the test set: 0.05%*.
- **Narration (25 words):**
  > "It handles judgment text too: provisions, statutes, dates, organisations. On the test set, only about one extracted span in two thousand isn't in the input."

### Scene 4 · 0:47–1:08 · Measured on someone else's test set
- **Visual:**
  - A2: zoom on the results table at the top of the README.
  - Then a full-screen animated bar chart built from the table, with bars appearing one at a time: **0.298**, **0.412**, **0.887**.
  - Optional 3-second cutaway to A13.
- **On-screen text:** *InLegalNER test set · expert-annotated · 4,501 rows · strict micro-F1*.
- **Narration (46 words):**
  > "I didn't grade it on a test set I built. InLegalNER is public and expert-annotated, and its test judgments are later than anything this model was trained on. The untuned base model scores 0.30. A 397-billion-parameter model, a hundred times bigger, scores 0.41. Nyaya-Extract scores 0.89."

### Scene 5 · 1:08–1:22 · Anyone can check it
- **Visual:** A3. Slowly scroll to the "Same run as reported?" section and highlight the GPU and MLX lines.
- **On-screen text:** *Kaggle T4 GPU: 0.903 · our run: 0.901 · same 500 test rows*.
- **Narration (28 words):**
  > "And you don't have to trust me. This public Kaggle notebook reloads the published weights on a free GPU and gets the same score on a 500-row sample."

### Scene 6 · 1:22–1:37 · Built on Adaption
- **Visual:**
  - 1:22–1:29: A4, the Adaption home page. Zoom gently towards the three cards: Adaptive Data, Train with AutoScientist, Visualize Data.
  - 1:29–1:37: cut to A5, the runs dashboard. Pan down the AutoScientist column ("Success", "Gain").
- **On-screen text:** *Adaptive Data → AutoScientist → Visualize*.
- **Narration (33 words):**
  > "Everything was built on Adaption. Adaptive Data labelled about twelve thousand raw court passages and headers for around 130 credits. AutoScientist trained all eight models in the study, and Visualize drew the charts."

### Scene 7 · 1:37–2:00 · With no expert labels at all?
- **Visual:**
  - A6, the AutoScientist page: hold on the win-rate chart (base 39 → adapted 61).
  - At 1:52, cut to A9 and highlight the **(e) Adaptive Data only** pair of bars: 0.76 and 0.18.
- **On-screen text:** *Adaptive Data labels only: judgment sentences 0.76 · case headers 0.18*.
- **Narration (53 words):**
  > "The interesting question is how far you get with no expert labels at all. Adaptive Data labelled about eleven thousand raw court passages under a written Blueprint, and AutoScientist trained on those labels alone. On judgment sentences, that got three quarters of the way to the expert-trained model. On case headers: just 0.18."

### Scene 8 · 2:00–2:24 · A second Blueprint, just for headers
- **Visual:**
  - 2:00–2:10: A7, the Blueprint text. Highlight the line "Label ONLY these 5 types" and the honorifics rule (rule 2).
  - 2:10–2:17: A8, the Visualize chat, showing the plain-English chart request and the chart it drew.
  - 2:17–2:24: A9, full screen. Animate a highlight from the (e) preamble bar (**0.18**) to the (f-strict) preamble bar (**0.85**).
- **On-screen text:**
  - *Case headers: 0.18 → 0.85 · judgment sentences unchanged*.
  - Then *Adaptive Data labels only: 0.79 overall (397B model: 0.41)*.
  - Small footnote: *plus 292 headers labelled from official court records*.
- **Narration (48 words):**
  > "So I wrote a second Blueprint, just for headers, tested it on a hundred held-out examples, and froze it. After retraining, header F1 went from 0.18 to 0.85, and judgment sentences didn't move. Trained on Adaption's labels, the model now scores 0.79 overall, almost double the 397B model."

### Scene 9 · 2:24–2:48 · The numbers that survived
- **Visual:**
  - 2:24–2:36: A10. Scroll to the heading "control result, and a retraction" and highlight the **Retracted:** line.
  - 2:36–2:48: A11. Highlight the heading "Correction and pre-registered sensitivity check" and the line "The partition year is not the decision year."
- **On-screen text:** *Every rule timestamped before its result · `runs/DECISIONS.md`*.
- **Narration (55 words):**
  > "Every model-selection rule was written down, with a timestamp, before I saw the result it depended on. When a control run showed an early gain came from an extra training epoch, I retracted it. When I found some of my own data was decided later than I'd claimed, I logged it and re-ran the experiment."

### Scene 10 · 2:48–3:00 · Close
- **Visual:**
  - 2:48–2:55: A12, the Hugging Face model page. Pan from the title to the files list.
  - 2:55–3:00: end card with the four links below on the light background, and the line *Built with Adaption*.
- **End-card text:**
  - huggingface.co/pbasheerabad/nyaya-extract-qwen3.5-4b
  - kaggle.com/models/pavanbasheerabad/nyaya-extract
  - github.com/pavanailabs/nyaya-extract
  - Dataset: huggingface.co/datasets/pbasheerabad/nyaya-extract-silver-legal-ner
- **Narration (17 words):**
  > "Weights, data, code and the notebook are open on Hugging Face and Kaggle. Nyaya-Extract: built with Adaption."

**Narration total:** about 390 words, which is about 2:50 at 140 words per minute.

---

## Fact sheet

Every number in the narration and overlays, with its source. If an asset disagrees with this table, this table wins. Tell the author rather than changing the number.

| Number used | Exact value | Source in the repo |
|---|---|---|
| 0.30 / 0.298, untuned Qwen3.5-4B, test micro-F1 | 0.2983 | `runs/b1_qwen35_4b_base/test_metrics.json` |
| 0.41 / 0.412, Qwen3.5-397B zero-shot with definitions | 0.4121 | `runs/b2_qwen35_397b_defs/test_metrics.json` |
| 0.89 / 0.887, Nyaya-Extract (released) | 0.8866 (CI 0.878–0.894) | `runs/run_c/test_metrics.json` |
| 4,501 test rows | 4,060 sentences + 441 headers | `data/eval` and the model card |
| 0.05% invented spans | 0.0005 | `runs/run_c/test_metrics.json` → `all.hallucinated_span_rate` |
| 0.903 vs 0.901 on 500 rows | GPU 0.903, MLX 0.901, Δ +0.003 (CI −0.001 to +0.010) | Kaggle notebook output; `runs/run_c/test_subset500_metrics.json` |
| About twelve thousand passages and headers; around 130 credits | 12,471 raw rows sent (plus 300 pilot rows); 129 credits | `runs/adaption_log.public.jsonl`; `docs/SUBMISSION.md` §4 |
| Eight models in the study | Runs a, a′, b, c, d, e, f, f-strict | Model card, ablation table |
| About eleven thousand passages (judgment Blueprint) | 11,265 rows in (e) | Model card |
| 0.76 judgment / 0.18 headers, Adaptive Data only (e) | 0.760 / 0.183 | `runs/run_e/test_metrics.json` |
| "Three quarters of the way" | (0.760 − 0.389) / (0.869 − 0.389) = 0.77 | B1 and (c) judgment slices |
| A hundred held-out headers | 100 train preambles, pilot F1 0.750 | `runs/DECISIONS.md` (13:17) |
| 0.18 → 0.85 headers; judgments unchanged | f-strict preamble 0.847; judgment 0.762 vs 0.760 | `runs/run_fs/test_metrics.json`, `runs/compare_fs_test.json` |
| 0.79 overall, Adaptive Data labels only | f-strict 0.791 (CI 0.779–0.801) | `runs/run_fs/test_metrics.json` |
| "Almost double the 397B" | 0.791 / 0.412 = 1.92× | — |
| 292 headers from official records | 292 SC preambles in the training data | Dataset card |
| AutoScientist win rate 39 → 61 | Platform metric for f-strict | A6 screenshot |

**Wording to keep exactly as written:**
- **"Adaption's labels" (scene 8).** The 292-header footnote must appear on screen while this is said.
- **"Later than anything this model was trained on" (scene 4).** This is true of the released model (c), whose added data is Supreme Court 2005–2016. Don't reword it as "all training data".
- **"Gets the same score on a 500-row sample" (scene 5).** The notebook re-runs the weights on 500 rows, not on the full 4,501.

---

## Scene list for generation tools (JSON)

```json
{
  "title": "Nyaya-Extract: built with Adaption",
  "duration_s": 180,
  "resolution": "1920x1080",
  "fps": 30,
  "repo": "https://github.com/pavanailabs/nyaya-extract",
  "raw_base": "https://raw.githubusercontent.com/pavanailabs/nyaya-extract/main/",
  "rules": [
    "use only listed assets plus plain text cards",
    "copy all numbers exactly",
    "no other Adaption pages; no API keys, settings or location widgets"
  ],
  "scenes": [
    {"n": 1, "start": 0, "end": 15, "assets": ["title_card", "docs/video/demo_examples.md#1"],
     "overlay": "Nyaya-Extract | Indian court judgments → structured legal data",
     "narration": "India's courts publish millions of judgments as unstructured text. Before anyone can search them, build citation graphs or triage legal-aid cases, someone has to pull out who the parties are, who decided, and which laws applied."},
    {"n": 2, "start": 15, "end": 35, "assets": ["https://github.com/pavanailabs/nyaya-extract/blob/main/docs/video/demo_examples.md"],
     "action": "show example 1 input, then output; box each extracted span in the input",
     "overlay": "14 entity types · strict JSON · every span copied from the input",
     "narration": "Nyaya-Extract is a four-billion-parameter open model, built with Adaption. Give it a case header or a judgment sentence, and it returns strict JSON for fourteen legal entity types: the court, judges, parties, lawyers, statutes, provisions, dates and more. Every span is copied word for word from the input."},
    {"n": 3, "start": 35, "end": 47, "assets": ["https://github.com/pavanailabs/nyaya-extract/blob/main/docs/video/demo_examples.md"],
     "action": "show example 2 input and output",
     "overlay": "Invented spans on the test set: 0.05%",
     "narration": "It handles judgment text too: provisions, statutes, dates, organisations. On the test set, only about one extracted span in two thousand isn't in the input."},
    {"n": 4, "start": 47, "end": 68, "assets": ["https://github.com/pavanailabs/nyaya-extract", "bar_chart:0.298,0.412,0.887", "release/visualize/01_test_f1_by_type.png"],
     "overlay": "InLegalNER test set · expert-annotated · 4,501 rows · strict micro-F1",
     "narration": "I didn't grade it on a test set I built. InLegalNER is public and expert-annotated, and its test judgments are later than anything this model was trained on. The untuned base model scores 0.30. A 397-billion-parameter model, a hundred times bigger, scores 0.41. Nyaya-Extract scores 0.89."},
    {"n": 5, "start": 68, "end": 82, "assets": ["https://www.kaggle.com/code/pavanbasheerabad/nyaya-extract-reproduce-the-headline-result"],
     "action": "scroll to the 'Same run as reported?' section; highlight the GPU and MLX lines",
     "overlay": "Kaggle T4 GPU: 0.903 · our run: 0.901 · same 500 test rows",
     "narration": "And you don't have to trust me. This public Kaggle notebook reloads the published weights on a free GPU and gets the same score on a 500-row sample."},
    {"n": 6, "start": 82, "end": 97, "assets": ["docs/video/screens/adaption_home.png", "docs/video/screens/adaption_runs_dashboard.png"],
     "overlay": "Adaptive Data → AutoScientist → Visualize",
     "narration": "Everything was built on Adaption. Adaptive Data labelled about twelve thousand raw court passages and headers for around 130 credits. AutoScientist trained all eight models in the study, and Visualize drew the charts."},
    {"n": 7, "start": 97, "end": 120, "assets": ["docs/video/screens/adaption_autoscientist_f_strict.png", "release/visualize/02_judgment_vs_preamble.png"],
     "action": "hold on win-rate chart; at 112s cut to chart and highlight the (e) bars 0.76 and 0.18",
     "overlay": "Adaptive Data labels only: judgment sentences 0.76 · case headers 0.18",
     "narration": "The interesting question is how far you get with no expert labels at all. Adaptive Data labelled about eleven thousand raw court passages under a written Blueprint, and AutoScientist trained on those labels alone. On judgment sentences, that got three quarters of the way to the expert-trained model. On case headers: just 0.18."},
    {"n": 8, "start": 120, "end": 144, "assets": ["https://github.com/pavanailabs/nyaya-extract/blob/main/src/nyaya_extract/preamble_f.py#L31-L52", "docs/video/screens/adaption_visualize_chat.png", "release/visualize/02_judgment_vs_preamble.png"],
     "action": "highlight 'Label ONLY these 5 types' and rule 2; then Visualize chat; then animate (e) preamble 0.18 → (f-strict) preamble 0.85",
     "overlay": "Case headers: 0.18 → 0.85 · judgment sentences unchanged | Adaptive Data labels only: 0.79 overall (397B model: 0.41)",
     "footnote": "plus 292 headers labelled from official court records",
     "narration": "So I wrote a second Blueprint, just for headers, tested it on a hundred held-out examples, and froze it. After retraining, header F1 went from 0.18 to 0.85, and judgment sentences didn't move. Trained on Adaption's labels, the model now scores 0.79 overall, almost double the 397B model."},
    {"n": 9, "start": 144, "end": 168, "assets": ["https://github.com/pavanailabs/nyaya-extract/blob/main/runs/DECISIONS.md?plain=1#L18-L22", "https://github.com/pavanailabs/nyaya-extract/blob/main/runs/DECISIONS.md?plain=1#L186-L196"],
     "action": "highlight the 'Retracted:' line, then the 'The partition year is not the decision year' line",
     "overlay": "Every rule timestamped before its result · runs/DECISIONS.md",
     "narration": "Every model-selection rule was written down, with a timestamp, before I saw the result it depended on. When a control run showed an early gain came from an extra training epoch, I retracted it. When I found some of my own data was decided later than I'd claimed, I logged it and re-ran the experiment."},
    {"n": 10, "start": 168, "end": 180, "assets": ["https://huggingface.co/pbasheerabad/nyaya-extract-qwen3.5-4b", "end_card"],
     "end_card": ["huggingface.co/pbasheerabad/nyaya-extract-qwen3.5-4b", "kaggle.com/models/pavanbasheerabad/nyaya-extract", "github.com/pavanailabs/nyaya-extract", "Dataset: huggingface.co/datasets/pbasheerabad/nyaya-extract-silver-legal-ner", "Built with Adaption"],
     "narration": "Weights, data, code and the notebook are open on Hugging Face and Kaggle. Nyaya-Extract: built with Adaption."}
  ]
}
```

---

## If you record it yourself instead
- **Browser:** record at 1080p with the zoom at 125%. Open each URL above in its own tab beforehand.
- **Timing:** keep every number on screen for at least 2 seconds.
- **On camera:** you can replace scenes 1 and 10 with yourself on camera, using the same narration.
