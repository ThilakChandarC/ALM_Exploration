"""Simple, generic answer scoring for all tasks, chosen by ``sample.meta["kind"]``.

* mc   (multiple choice, incl. a/b answers): find the option letter in the response and compare it with
       ``sample.label``. A sanity check of the answers; it does not reproduce the official benchmark parsers exactly.
* asr  word error rate (WER, %) against ``meta["transcription"]``.
* open short answer: correct if the reference answer (``sample.label``) appears in the response.
* free captions / open-ended chat: only stored (references are logged) for metrics such as CIDEr or an LLM judge later.
"""

import ast
import re

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def extract_letter(text, options):
    """Answer letter from a response such as "B", "b)", "(C) mountain", "The answer is D" or "They are on a farm"."""
    valid = LETTERS[: len(options)]
    text = text.strip()
    # 1) an explicit "answer is X" / "option X" (the last one, for responses that reason first, e.g. PCA-Bench)
    stated = re.findall(r"(?i:answer|option)\s*(?:is)?\s*:?\s*\(?([A-Z])\)?(?![A-Za-z])", text)
    stated = [c for c in stated if c in valid]
    if stated:
        return stated[-1]
    # 2) the response is or starts with the letter: "B", "b.", "a)", "(C) mountain"
    m = re.match(r"\(?([A-Za-z])(?:\)|[.:,]|$)", text)
    if m and m.group(1).upper() in valid:
        return m.group(1).upper()
    # 3) a standalone capital letter anywhere, e.g. "I think C."
    for c in re.findall(r"\b([A-Z])\b", text):
        if c in valid:
            return c
    # 4) exactly one option text is mentioned
    hits = [i for i, o in enumerate(options) if str(o).strip() and str(o).strip().lower() in text.lower()]
    return valid[hits[0]] if len(hits) == 1 else ""


def clean_asr(response):
    """Remove the "Spoken Content:" style prefix the ASR prompt asks for."""
    for marker in ("spoken content:", "content:", "transcription:", "transcript:"):
        if marker in response.lower():
            response = re.split(re.escape(marker), response, flags=re.IGNORECASE)[1]
            break
    return response.replace("<transcribed text here>", "").strip()


def normalize(text):
    text = re.sub(r"[.!?,;:\"()\[\]{}]", " ", text.lower())
    return re.sub(r"\s+", " ", re.sub(r"[-']", "", text)).strip()


def wer_percent(reference, hypothesis):
    import jiwer

    ref, hyp = normalize(reference), normalize(hypothesis)
    return 100.0 * jiwer.wer(ref, hyp) if ref and hyp else 100.0


def open_answer_correct(response, answer):
    """Any gold answer (a string or a list of strings) appears as a word/number sequence in the response."""
    try:
        golds = ast.literal_eval(answer) if str(answer).strip().startswith("[") else [answer]
    except (ValueError, SyntaxError):
        golds = [answer]
    response = " " + normalize(response) + " "
    return any(normalize(str(g)) and f" {normalize(str(g))} " in response for g in golds)


def score(sample, response):
    kind = sample.meta["kind"]
    if kind == "asr":
        hypothesis = clean_asr(response)
        return {"prediction": hypothesis, "wer": wer_percent(sample.meta["transcription"], hypothesis)}
    if kind == "free":
        return {"prediction": response.strip()}
    if kind == "open":
        return {"prediction": response.strip(), "correct": open_answer_correct(response, sample.label)}
    prediction = extract_letter(response, sample.meta["options"])
    return {"prediction": prediction, "correct": prediction == sample.label}
