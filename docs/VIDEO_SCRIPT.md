# Nyaya-Extract: 3-minute video script

Target length 2:50–3:00. You on camera for the open and close; screen recording for the rest. **On screen** says what to show; **Say** is the voiceover.

---

## 0:00–0:20 · The problem

**On screen:** a scanned High Court judgment PDF, scrolling past the dense header (parties, counsel, bench).

**Say:** "India's courts publish millions of judgments, but as unstructured PDFs. Before anyone can search them, build citation graphs or triage legal-aid cases, someone has to pull out who the parties are, who decided, which laws were applied and which cases were cited. I built a small open model that does exactly that."

## 0:20–0:45 · What it does

**On screen:** the usage snippet from the model card, run in a notebook. Show the input sentence, then the JSON output.

**Say:** "Nyaya-Extract is a 4-billion-parameter model. You give it a judgment sentence or a header, and it returns strict JSON for 14 legal entity types. Every span is copied word for word from the input; it essentially never invents a name or a citation. It runs on one GPU, or on a laptop."

## 0:45–1:25 · Does it work? Measured on someone else's test set

**On screen:** the headline table, with the three bars appearing one at a time: 0.298 → 0.412 → 0.887.

**Say:** "I didn't grade it on a test set I built. InLegalNER is expert-annotated and time-split: the test judgments come from later years than anything used in training. The untuned base model scores 0.30 F1. A 397-billion-parameter model, a hundred times bigger, scores 0.41. Nyaya-Extract scores 0.89. And you don't have to trust me: this Kaggle notebook reloads the public weights on a free GPU and reproduces the number."

**On screen:** the Kaggle notebook output, with the lines "GPU 0.903 / MLX 0.901" highlighted.

## 1:25–2:20 · What Adaption made possible

**On screen:** the Adaption app. Show the Blueprint text, then an Adaptive Data job, then the AutoScientist experiment page.

**Say:** "The interesting question is how far you get with no expert labels at all. I used Adaption's Adaptive Data to label about twelve thousand raw Supreme Court and High Court passages under a written Blueprint. AutoScientist trained on those labels alone. That model beats the 397B model on test, 0.51 against 0.41, and on judgment sentences it gets three quarters of the way to the expert-trained model."

**On screen:** Visualize chart 2 (judgment vs preamble).

**Say:** "Visualize showed exactly where it fell short: judgment headers. So I wrote a second Blueprint just for headers. That took Adaptive Data's own label quality from 0.20 to 0.75 F1 before training anything." **«Add the (f) result here: "…and the retrained model now scores X on headers."»**

## 2:20–2:45 · Rigour

**On screen:** scroll through `DECISIONS.md`, pausing on a timestamp and on the retraction paragraph.

**Say:** "Every model-selection rule was written down, with a timestamp, before I saw the result it depended on. When a control run showed that an early gain came from an extra training epoch rather than from the data, I retracted it in public. The numbers you've seen are the ones that survived."

## 2:45–3:00 · Close

**On screen:** the Hugging Face and Kaggle pages, then the GitHub repo.

**Say:** "Weights, adapter, dataset, code and the reproduce notebook are all open on Hugging Face and Kaggle. Nyaya-Extract: Indian court judgments in, structured legal data out. Built with Adaption."

---

**Recording tips**
- Record the screen at 1080p and zoom the browser to 125% so text stays legible.
- Pre-run the usage snippet so the output appears instantly; don't wait on a live model load.
- Keep each on-screen number visible for at least 2 seconds.
