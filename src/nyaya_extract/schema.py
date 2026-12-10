"""Task schema for Nyaya-Extract: Indian court judgment text -> legal entities as JSON."""

ENTITY_TYPES = (
    "COURT",
    "PETITIONER",
    "RESPONDENT",
    "JUDGE",
    "LAWYER",
    "DATE",
    "ORG",
    "GPE",
    "STATUTE",
    "PROVISION",
    "PRECEDENT",
    "CASE_NUMBER",
    "WITNESS",
    "OTHER_PERSON",
)

SYSTEM_PROMPT = (
    "You extract legal named entities from Indian court judgment text. "
    "Return only a JSON object of the form "
    '{"entities": [{"type": TYPE, "text": SPAN}, ...]}. '
    "TYPE is one of: " + ", ".join(ENTITY_TYPES) + ". "
    "SPAN must be copied verbatim from the input. List entities in order of appearance; "
    "repeat an entity each time it occurs. Never invent names, statutes or citations. "
    'If there are no entities, return {"entities": []}.'
)


def user_prompt(text: str) -> str:
    return f"Text:\n{text}"

# Paraphrased from the InLegalNER annotation guidelines (Kalamkar et al., NLLP 2022).
TYPE_DEFINITIONS = """Type definitions:
COURT: name of a court (the deciding court or any court mentioned).
PETITIONER: petitioners / appellants / revisionists of the current case.
RESPONDENT: respondents / defendants / opposite parties of the current case.
JUDGE: judges of the current case, or judges of earlier cases mentioned.
LAWYER: counsel for the parties.
DATE: any date mentioned.
ORG: organisations other than courts (banks, companies, police stations, government departments, PSUs).
GPE: geopolitical places: countries, states, cities, districts, villages.
STATUTE: name of an act or law (e.g. "Indian Penal Code", "Constitution of India").
PROVISION: sections, sub-sections, articles, orders, rules (e.g. "Section 302", "Article 21").
PRECEDENT: a past case cited, as party names plus citation if present (e.g. "X v. State of Y, (2001) 3 SCC 45").
CASE_NUMBER: case numbers other than those inside a PRECEDENT.
WITNESS: witnesses in the current case.
OTHER_PERSON: any other person (not petitioner, respondent, judge, lawyer or witness)."""
