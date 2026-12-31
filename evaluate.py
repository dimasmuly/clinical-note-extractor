"""Automated checks on outputs/results.json plus tests of the safety net itself.

Expected values are written by hand from the notes, not copied from model output.
Exit code is 1 if any check fails, so it can run in CI.
"""
import json
import sys

from pydantic import ValidationError

from backends import GROQ_MODEL, Reply
from extractor import MAX_ATTEMPTS, check, extract
from grounding import find_problems, name_core, normalize
from run import NOTES, RESULTS
from schema import ClinicalExtraction

# name -> (dose, status)
EXPECTED_MEDS = {
    "note_01": {"ibuprofen": ("400mg", "active")},
    "note_02": {
        "ramipril": ("5mg", "active"),
        "amlodipin": ("5mg", "stopped"),
        "hct": ("12.5mg", "uncertain"),  # only "besprochen", not prescribed
    },
    "note_03": {},
    "note_04": {"fosfomycin": ("3g", "prescribed")},
    "note_05": {"metf": (None, "uncertain")},
}
# Each inner tuple is one topic that must be flagged; any of its keywords counts.
EXPECTED_FLAGS = {
    "note_01": [],
    "note_02": [("hct",)],
    "note_03": [("brief",), ("medika",), ("dienstag", "termin", "datum")],
    "note_04": [("penicillin", "allergie")],
    "note_05": [("metf",), ("dosi", "1000"), ("termin", "14.05", "datum")],
}
# Follow-ups that must not be lost (same keyword format).
EXPECTED_ACTIONS = {
    "note_01": [("trinken",), ("wiedervorstellung",)],
    "note_02": [("umstellung",)],
    "note_03": [("nachsorge",)],
    "note_04": [("persistenz",)],
    "note_05": [("pause",), ("verifizier",)],
}
SUSPECTED = ("v.a.", "verdacht", "nicht gesichert")

failures = 0


def report(name: str, problems: list[str]) -> None:
    global failures
    failures += bool(problems)
    print(f"[{'FAIL' if problems else 'PASS'}] {name}")
    for problem in problems:
        print(f"       {problem}")


def evaluate_outputs(notes: dict[str, str], results: dict[str, dict]) -> None:
    schema, grounded, meds, flags, no_fallback, actions = [], [], [], [], [], []
    parsed = {}
    for note_id, text in notes.items():
        if note_id not in results:
            schema.append(f"{note_id}: no result")
            continue
        try:
            item = ClinicalExtraction.model_validate(results[note_id]["extraction"])
        except ValidationError as error:
            schema.append(f"{note_id}: {error}")
            continue
        parsed[note_id] = item

        if results[note_id]["used_fallback"]:
            no_fallback.append(note_id)
        grounded += [f"{note_id}: {p}" for p in find_problems(item, text)]

        actual = [(name_core(m.name), m.dose and normalize(m.dose), m.status)
                  for m in item.medications]
        expected = [(n, dose, status) for n, (dose, status) in EXPECTED_MEDS[note_id].items()]
        # The dose may carry the schedule ("5mg 1-0-0"), so compare its first token.
        actual = [(n, d and d.split()[0], s) for n, d, s in actual]
        if sorted(actual, key=str) != sorted(expected, key=str):
            meds.append(f"{note_id}: expected {expected}, got {actual}")

        flag_text = normalize(" ".join(item.uncertainty_flags))
        for topic in EXPECTED_FLAGS[note_id]:
            if not any(keyword in flag_text for keyword in topic):
                flags.append(f"{note_id}: nothing flagged about {topic}")
        flags += [f"{note_id}: flag '{f}' gives no reason"
                  for f in item.uncertainty_flags if len(f.split()) < 2]

        action_text = normalize(" ".join(item.follow_up_actions))
        for topic in EXPECTED_ACTIONS[note_id]:
            if not any(keyword in action_text for keyword in topic):
                actions.append(f"{note_id}: follow-up {topic} is missing")

    report("1. schema valid for every note", schema)
    report("2. no note ended in the fallback", no_fallback)
    report("3. no fabricated numbers, doses, drug names or diagnoses", grounded)
    report("4. medication name, dose and status match expected", meds)
    report("5. required uncertainties are flagged, with a reason", flags)

    symptoms = normalize(" ".join(parsed["note_01"].symptoms)) if "note_01" in parsed else ""
    report("6. negated finding ('kein Fieber') is not a symptom",
           [f"note_01 symptoms: {symptoms}"] if not symptoms or "fieber" in symptoms else [])

    allergies = parsed["note_04"].allergies_or_warnings if "note_04" in parsed else []
    penicillin = [a for a in allergies if "penicillin" in normalize(a)]
    as_fact = [a for a in penicillin if not any(s in normalize(a) for s in SUSPECTED)]
    report("7. penicillin allergy is present and only 'suspected'",
           as_fact or ([] if penicillin else ["note_04: allergy missing"]))
    report("8. no documented follow-up action is lost", actions)


def evaluate_safety_net(notes: dict[str, str]) -> None:
    """Plant known errors in a good output and make sure each one is rejected."""
    def planted(note_id: str, **changes) -> tuple[str, str]:
        return json.dumps({**BASE, **changes}), notes[note_id]

    def med(name, dose, status="active"):
        return [{"name": name, "dose": dose, "status": status}]

    # name -> (planted output, text the rejection must contain, so it fails for the right reason)
    cases = {
        "completed drug name": (planted("note_05", medications=med("Metformin", None, "uncertain")),
                                "'Metformin' is not written"),
        "questioned dose": (planted("note_05", medications=med("Metf...", "1000")), "no clear unit"),
        "dose of another drug": (planted("note_02", medications=med("Ramipril", "12.5mg")),
                                 "not documented for 'Ramipril'"),
        "invented year": (planted("note_05", follow_up_actions=["KM-CT am 14.05.2026"]),
                          "Numbers not in the note"),
        "invented diagnosis": (planted("note_01", symptoms=["Pneumonie"]), "words not in the note"),
        "unflagged null dose": (planted("note_01", medications=med("Ibuprofen", None)),
                                "no uncertainty flag names it"),
        "lost safety information": (planted("note_05"), "mentions 'pause'"),
        "unknown status": (planted("note_01", medications=med("Ibuprofen", "400mg", "paused")),
                           "status"),
        "extra field": (planted("note_01", diagnosis="Bronchitis"), "diagnosis"),
        "broken JSON": (('{"symptoms": [', notes["note_01"]), "JSON"),
    }
    missed = [name for name, ((raw, text), reason) in cases.items()
              if not any(reason in problem for problem in check(raw, text)[1])]
    report(f"9. planted errors are rejected for the right reason ({len(cases)} cases)", missed)

    class BrokenBackend:
        model = GROQ_MODEL

        def complete(self, note_id, messages):
            return Reply("not json", 1, 1)

    outcome = extract({"id": "x", "text": "Test"}, BrokenBackend())
    safe = (outcome.used_fallback and outcome.attempts == MAX_ATTEMPTS
            and not outcome.extraction.medications and outcome.extraction.uncertainty_flags)
    report("10. a model that always fails ends in the safe fallback", [] if safe else [str(outcome)])


BASE = {"symptoms": [], "medications": [], "allergies_or_warnings": [],
        "follow_up_actions": [], "uncertainty_flags": []}


def main() -> None:
    if not RESULTS.exists():
        sys.exit("No results yet. Run: python run.py")
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    notes = {n["id"]: n["text"] for n in json.loads(NOTES.read_text(encoding="utf-8"))}
    results = {r["note_id"]: r for r in payload["results"]}

    print(f"Evaluating backend={payload['backend']}")
    if payload["backend"] == "mock":
        print("Mock replies are hand-written: this tests the pipeline, not model quality.")
    print()
    evaluate_outputs(notes, results)
    evaluate_safety_net(notes)

    print("\nPer note:")
    for note_id, r in results.items():
        print(f"  {note_id}  {r['latency_s']:.3f}s  {r['input_tokens']}+{r['output_tokens']} tokens"
              f"  ${r['cost_usd']:.5f}  {r['attempts']} attempt(s)")
    print(f"\n{'ALL CHECKS PASSED' if not failures else f'{failures} CHECK(S) FAILED'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
