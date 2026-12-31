"""Deterministic anti-hallucination checks: is every risky value really in the note?

The schema only proves the *shape* is right. "Metformin 1000 mg" is perfectly valid
JSON for note_05 and still a dangerous guess, so we compare the output to the source.
"""
import re

from schema import ClinicalExtraction

UNIT = r"(?:mg|g|µg|mcg|ml|ie|tabletten?|tropfen|hub)"

# If the note mentions one of these, the output must too. Losing them is a safety risk.
SAFETY_CUES = ("pause", "allergie")


def normalize(text: str) -> str:
    """Lowercase, fold umlauts (the notes use 'ue'), and make '5 mg' equal '5mg'."""
    text = text.lower()
    for umlaut, ascii_form in {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}.items():
        text = text.replace(umlaut, ascii_form)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(rf"(\d) (?={UNIT}\b)", r"\1", text)


def numbers(text: str) -> set[str]:
    return {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


def name_core(name: str) -> str:
    """'Metf...' -> 'metf'"""
    return normalize(name).strip(" .?")


def dose_belongs_to(name: str, dose: str, source: str) -> bool:
    """The dose must be the first number written after some mention of the drug."""
    for mention in re.finditer(rf"\b{re.escape(name)}\b", source):
        tail = source[mention.end():]
        first_digit = re.search(r"\d", tail)
        if first_digit:
            tail = tail[first_digit.start():]
            if re.match(rf"{re.escape(dose)}(?!\w)", tail):
                return True
    return False


def ungrounded_words(text: str, source: str) -> list[str]:
    """Words (5+ letters) absent from the note. A 5-letter prefix tolerates German endings."""
    words = re.findall(r"[a-z]{5,}", normalize(text))
    return [w for w in words if w[:5] not in source and w != "verdacht"]


def find_problems(result: ClinicalExtraction, note_text: str) -> list[str]:
    """Return human-readable problems. They are sent back to the model on retry."""
    source = normalize(note_text)
    problems = []

    # 1. No number (dose, date, vital sign) may appear that is not in the note.
    invented = numbers(result.model_dump_json()) - numbers(note_text)
    if invented:
        problems.append(f"Numbers not in the note: {sorted(invented)}")

    # 2. Medications: name as written, complete dose, doubts flagged.
    flags = normalize(" ".join(result.uncertainty_flags))
    for med in result.medications:
        name = name_core(med.name)
        if not name or not re.search(rf"\b{re.escape(name)}\b", source):
            problems.append(f"Medication '{med.name}' is not written like this in the note")
        if med.dose is not None:
            dose = normalize(med.dose)
            if not re.search(rf"\d{UNIT}\b", dose):
                problems.append(f"Dose '{med.dose}' has no clear unit; use null and flag it")
            elif not dose_belongs_to(name, dose, source):
                problems.append(f"Dose '{med.dose}' is not documented for '{med.name}'")
        if (med.dose is None or med.status == "uncertain") and name not in flags:
            problems.append(f"'{med.name}' is incomplete/uncertain but no uncertainty flag names it")

        if med.dose is None and "dosi" not in flags:
            problems.append(f"'{med.name}' has no dose but no uncertainty flag mentions the Dosis")

    # 3. Safety-relevant information must not be dropped.
    output = normalize(result.model_dump_json())
    for cue in SAFETY_CUES:
        if cue in source and cue not in output:
            problems.append(f"The note mentions '{cue}' but the output lost it")

    # 4. Symptoms and allergies must reuse the note's words (blocks invented diagnoses).
    for item in result.symptoms + result.allergies_or_warnings:
        unknown = ungrounded_words(item, source)
        if unknown:
            problems.append(f"'{item}' uses words not in the note: {unknown}")

    return problems
