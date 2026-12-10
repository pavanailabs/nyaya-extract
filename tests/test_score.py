import json

from nyaya_extract.score import evaluate, parse_output, score_example

GOLD = {
    "id": "1",
    "source": "judgment",
    "text": "The appellant relied on Section 302 of the Indian Penal Code before the Supreme Court.",
    "entities": [
        {"type": "PROVISION", "text": "Section 302"},
        {"type": "STATUTE", "text": "Indian Penal Code"},
        {"type": "COURT", "text": "Supreme Court"},
    ],
}


def raw(ents):
    return json.dumps({"entities": ents})


def test_perfect():
    r = evaluate([GOLD], {"1": raw(GOLD["entities"])}, n_boot=0)["all"]
    assert r["micro_f1"] == 1.0 and r["json_valid_rate"] == 1.0 and r["hallucinated_span_rate"] == 0.0


def test_normalization_and_fences():
    out = "```json\n" + raw([{"type": "statute", "text": " indian  penal code."}]) + "\n```"
    c = score_example(GOLD, out)
    assert c.tp["STATUTE"] == 1 and c.fn["PROVISION"] == 1 and c.fn["COURT"] == 1


def test_wrong_type_is_fp_and_fn():
    c = score_example(GOLD, raw([{"type": "ORG", "text": "Supreme Court"}]))
    assert c.fp["ORG"] == 1 and c.fn["COURT"] == 1 and c.tp["COURT"] == 0


def test_partial_span_not_credited():
    c = score_example(GOLD, raw([{"type": "PROVISION", "text": "Section 302 of the Indian Penal Code"}]))
    assert c.tp["PROVISION"] == 0 and c.fp["PROVISION"] == 1


def test_invalid_json_counts_all_fn():
    r = evaluate([GOLD], {"1": "Sure! Here are the entities: Section 302"}, n_boot=0)["all"]
    assert r["json_valid_rate"] == 0.0 and r["micro_recall"] == 0.0


def test_hallucination_rate():
    c = score_example(GOLD, raw([{"type": "PRECEDENT", "text": "State v. Kumar"}, {"type": "COURT", "text": "Supreme Court"}]))
    assert c.n_halluc == 1 and c.n_pred == 2


def test_duplicates_multiset():
    g = dict(GOLD, entities=[{"type": "COURT", "text": "Supreme Court"}] * 2)
    c = score_example(g, raw([{"type": "COURT", "text": "Supreme Court"}] * 3))
    assert c.tp["COURT"] == 2 and c.fp["COURT"] == 1


def test_missing_prediction_and_ci():
    res = evaluate([GOLD, dict(GOLD, id="2")], {"1": raw(GOLD["entities"])}, n_boot=200)
    assert res["n_missing_predictions"] == 1
    lo, hi = res["all"]["micro_f1_ci95"]
    assert 0.0 <= lo <= hi <= 1.0


def test_parse_rejects_bad_schema():
    assert parse_output('{"entities": [{"type": "COURT"}]}') is None
    assert parse_output('{"entities": []}') == []


def test_paired_bootstrap_identical_is_zero():
    from nyaya_extract.compare import paired_bootstrap

    gold = [dict(GOLD, id=str(i), url=f"d{i % 3}") for i in range(6)]
    p = {g["id"]: raw(GOLD["entities"]) for g in gold}
    r = paired_bootstrap(gold, p, p, n=100)
    assert r["delta"] == 0 and r["delta_ci95"] == (0.0, 0.0) and r["n_docs"] == 3
