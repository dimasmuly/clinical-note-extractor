# Clinical Note Extractor

Extracts a strict JSON structure from 5 synthetic German clinical notes, and refuses to
pass on doses, dates or drug names that are not in the source text.

## Setup and run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run.py && .venv/bin/python evaluate.py
```

Needs Python 3.10+. This uses the offline **mock** backend, so no API key is needed.
To run a real open-weight model (`openai/gpt-oss-120b`) on Groq's free plan, create a key at
console.groq.com and:

```bash
cp .env.example .env   # then put your key in .env (git-ignored)
.venv/bin/python run.py --backend groq && .venv/bin/python evaluate.py
```

Output goes to `outputs/results.json`, with latency, tokens and estimated cost per note.
On the free plan, latency includes waiting for the tokens-per-minute limit: about 1-2 s per
note without waiting, 10 s or more with it. Cost is the list price; the free plan is not billed.

## How it works

```
note -> prompt -> model -> Pydantic schema -> grounding check -> result
                    ^                               |
                    +--- retry with the reasons ----+   after 3 attempts: safe fallback
```

| File | Purpose |
|---|---|
| `schema.py` | Output contract: no extra fields, no type coercion |
| `prompt.py` | System prompt and retry message |
| `grounding.py` | Rejects values not found in the note, unflagged gaps and lost safety cues |
| `backends.py` | Groq and mock behind the same interface, plus prices |
| `extractor.py` | Validate, retry, fall back |
| `evaluate.py` | 10 checks against hand-written expected values |

The fallback is an empty extraction with a flag asking for manual review.

## What the mock does and does not show

The mock replays hand-written answers. It tests validation, retry, fallback and evaluation,
**not** how well a model reads German notes. Its token counts are rough estimates and its
latency is not a model's. `note_05` starts with a planted hallucination ("Metformin 1000 mg")
to show the rejection and retry.

## Observed with the real model

With the final prompt, two full Groq runs gave one 10/10 pass and one run with failures. In the
failing run the model dropped the medication pause in `note_05`, then wrote the date as "10.05"
instead of "14.05." in both retries. The grounding check rejected all three answers and the note
ended in the safe fallback. The evaluation counts a fallback as a failure on purpose: it is safe,
but the information still has to be extracted by a person.

## Interpretation choices

- **note_02:** HCT is `uncertain`, because the switch was only "besprochen" (discussed).
- **note_05:** the name stays `Metf...` and the dose is `null`. "1000?" has no unit and is questioned.
- The schema has no diagnosis field, so documented conditions (e.g. Zystitis) go in `symptoms`.

## Known limits

- The word check on symptoms and allergies is lexical. It catches "Pneumonie", but not a wrong
  negation; evaluation check 6 covers that for note_01 only.
- The model is not fully deterministic, even at temperature 0. One passing run is not proof.
- `SAFETY_CUES` in `grounding.py` is a short hand-made list ("pause", "allergie"), written after
  seeing the model drop a medication pause in note_05.
- `follow_up_actions` and `uncertainty_flags` are only checked for invented numbers.
- Five notes are too few to measure accuracy.
- Real patient data would need a data-protection review before being sent to any external API.

## Decision Log

1. **Built first:** the Pydantic schema, then the prompt and the grounding check, because valid JSON can still contain an invented dose.
2. **Biggest tradeoff:** strictness over coverage. The grounding check can reject a correct paraphrase, but a retry or manual review is safer than a wrong dose.
3. **Where AI tools helped:** I used an AI coding assistant for most of the code, the prompt, the mock replies and the evaluation, which left time to test with a real model (`gpt-oss-120b` on Groq).
4. **Where AI tools fell short:** the first AI-written evaluation passed 9/9 while the output had lost the medication pause in `note_05`. Reading the output exposed it, and check 8 was added.
5. **Still unstable:** in one run the model wrote "10.05" instead of "14.05." The check blocked it and the note went to the safe fallback.
6. **With another day:** make `note_05` stable, flag that the patient stopped Amlodipin on their own (`note_02`), and add more notes labelled by a clinician.
