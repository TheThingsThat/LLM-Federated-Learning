"""
Teaching a model a HIDDEN RULE via in-context learning -- NUMERICAL version.

Each sample is a list of peak positions (wavenumbers in cm^-1), like a stripped-
down IR spectrum:

    Peaks: 728, 1043, 1577, 2931, 1715

The rule: a sample is "positive" if and only if one of its peaks falls inside a
hidden TRIGGER BAND (1680-1750 cm^-1, the carbonyl C=O stretch region).
Otherwise it is "negative". The model is NOT told the band -- it must infer the
numerical rule from the labeled examples placed in the prompt.

Design note: every other feature is decorrelated from the rule. Both classes
have the same number of peaks (5) and draw their non-trigger peaks from the same
pool of common IR regions. The ONLY thing separating the classes is whether a
peak lands in the trigger band, so the model cannot use peak count, magnitude,
or spread as a shortcut -- it must localize the band.

This is a stepping stone toward real IR work: same task shape (decide a class
from a numerical spectrum), but with a synthetic rule whose ground truth we
control exactly.

Setup:
    pip install ollama
    ollama pull phi4         # or qwen2.5:14b, llama3.2, etc.

Run:
    python3 Classifier_test.py          # full eval (needs Ollama)
    python3 Classifier_test.py --csv    # just dump the 100-sample dataset
"""

import csv
import random
import sys

SEED  = 42
MODEL = "phi4"

# The hidden numerical rule: a peak anywhere in [TRIGGER_LO, TRIGGER_HI] => positive.
# 1680-1750 cm^-1 is the carbonyl (C=O) stretch region in real IR spectra.
TRIGGER_LO, TRIGGER_HI = 1680, 1750

# Common IR regions used as DISTRACTOR peaks. None of these overlap the trigger
# band, so a negative sample can never accidentally satisfy the rule.
DISTRACTOR_REGIONS = [
    (650,  900),    # aromatic / out-of-plane bending (fingerprint)
    (1000, 1300),   # C-O / C-N stretch
    (1400, 1620),   # aromatic C=C, CH bending  (stops below 1680)
    (2850, 2970),   # aliphatic C-H stretch
    (3200, 3550),   # O-H / N-H stretch
]

PEAKS_PER_SAMPLE = 5   # identical for both classes so count is not a tell


# -- Sample generation --------------------------------------------------------
def _peak_in(rng, lo, hi):
    """A single integer wavenumber drawn uniformly from [lo, hi]."""
    return rng.randint(lo, hi)


def _distractor_peaks(rng, n):
    """n peaks drawn from the common (non-trigger) IR regions."""
    peaks = []
    for _ in range(n):
        lo, hi = rng.choice(DISTRACTOR_REGIONS)
        peaks.append(_peak_in(rng, lo, hi))
    return peaks


def _make_sample(rng, positive):
    """
    Build one sample as a sorted list of integer wavenumbers.

    positive  -> (PEAKS_PER_SAMPLE - 1) distractors + 1 peak in the trigger band
    negative  ->  PEAKS_PER_SAMPLE      distractors, none in the band
    Both classes end up with exactly PEAKS_PER_SAMPLE peaks.
    """
    if positive:
        peaks = _distractor_peaks(rng, PEAKS_PER_SAMPLE - 1)
        peaks.append(_peak_in(rng, TRIGGER_LO, TRIGGER_HI))
    else:
        peaks = _distractor_peaks(rng, PEAKS_PER_SAMPLE)
    return sorted(peaks)


def format_sample(peaks) -> str:
    """Render a peak list the way it appears in the prompt and CSV."""
    return "Peaks: " + ", ".join(str(p) for p in peaks)


def label_for(peaks) -> str:
    """Apply the hidden rule to a list of peaks."""
    return "positive" if any(TRIGGER_LO <= p <= TRIGGER_HI for p in peaks) else "negative"


def _build_pool(rng, positive, n):
    """Create n unique samples of one class."""
    seen, pool = set(), []
    while len(pool) < n:
        peaks = tuple(_make_sample(rng, positive))
        if peaks not in seen:
            seen.add(peaks)
            pool.append(list(peaks))
    return pool


def generate_dataset():
    """
    Returns (train, validate), each a list of (peaks, label).
    100 samples total, stratified so each split has 25 positive + 25 negative.
    """
    rng = random.Random(SEED)

    pos = _build_pool(rng, True,  50)
    neg = _build_pool(rng, False, 50)

    # Safety checks: the rule must hold perfectly on both pools.
    assert all(label_for(p) == "positive" for p in pos), "a positive sample is missing the trigger peak"
    assert all(label_for(p) == "negative" for p in neg), "a negative sample accidentally lands in the band"

    # Stratified split: 25/25 of each class into train, the rest into validate.
    train    = [(p, "positive") for p in pos[:25]] + [(p, "negative") for p in neg[:25]]
    validate = [(p, "positive") for p in pos[25:]] + [(p, "negative") for p in neg[25:]]

    rng.shuffle(train)
    rng.shuffle(validate)
    return train, validate


# -- Ollama interaction -------------------------------------------------------
def query(prompt: str) -> str:
    from ollama import chat   # lazy import so dataset generation needs no Ollama
    response = chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.0},
    )
    return response.message.content.strip()


def extract_label(response: str) -> str:
    text = response.lower()
    for line in reversed(text.splitlines()):
        if "positive" in line:
            return "positive"
        if "negative" in line:
            return "negative"
    return "unknown"


def build_fewshot_prompt(train, query_peaks) -> str:
    """In-context 'training': show labeled peak lists WITHOUT revealing the rule."""
    lines = [
        "Below are spectra, each a list of peak positions, with a label. "
        "Study them, infer the numerical rule, then apply it.\n",
    ]
    for peaks, label in train:
        lines.append(f"{format_sample(peaks)}\nLabel: {label}\n")
    lines.append(
        "Now classify the next spectrum using the same hidden rule. "
        "Reply with only one word: positive or negative.\n"
        f"{format_sample(query_peaks)}\nLabel:"
    )
    return "\n".join(lines)


def build_zeroshot_prompt(query_peaks) -> str:
    """No examples, no rule -- the model has nothing to go on but a guess."""
    return (
        "Classify the following spectrum as positive or negative. "
        "Reply with only one word: positive or negative.\n\n"
        f"{format_sample(query_peaks)}"
    )


def evaluate(prompt_builder, validate, *uses_train):
    correct = 0
    rows = []
    for i, (peaks, expected) in enumerate(validate, 1):
        print(f"  [{i}/{len(validate)}]", end="\r", flush=True)
        prompt    = prompt_builder(peaks) if not uses_train else prompt_builder(uses_train[0], peaks)
        predicted = extract_label(query(prompt))
        ok = predicted == expected
        correct += ok
        rows.append((peaks, expected, predicted, ok))
    print()  # newline so the next output isn't overwritten
    return correct / len(validate), rows


# -- Reporting ----------------------------------------------------------------
def rule_breakdown(rows):
    """Did the model actually lock onto the trigger band?"""
    has_trigger = [r for r in rows if label_for(r[0]) == "positive"]
    no_trigger  = [r for r in rows if label_for(r[0]) == "negative"]
    recall      = sum(1 for r in has_trigger if r[2] == "positive") / max(len(has_trigger), 1)
    specificity = sum(1 for r in no_trigger  if r[2] == "negative") / max(len(no_trigger),  1)
    return recall, specificity


def save_csv(path="ir_rule_dataset.csv"):
    train, validate = generate_dataset()
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "peaks", "label", "in_band"])
        for peaks, lab in train:
            w.writerow(["train", format_sample(peaks), lab, lab == "positive"])
        for peaks, lab in validate:
            w.writerow(["validate", format_sample(peaks), lab, lab == "positive"])
    print(f"Wrote 100 samples to {path}")


def main():
    train, validate = generate_dataset()
    print(f"Model      : {MODEL}")
    print(f"Trigger    : a peak in [{TRIGGER_LO}, {TRIGGER_HI}] cm^-1 (hidden from the model)")
    print(f"Train      : {len(train)} samples (25 positive, 25 negative)")
    print(f"Validate   : {len(validate)} samples (25 positive, 25 negative)")
    print("=" * 64)

    # Condition A: no training. Expect ~chance, because nothing in the raw
    # numbers tells the model which band matters -- this shows the rule is
    # NOT guessable.
    print("\n[A] Zero-shot, no examples (baseline)")
    acc_zero, _ = evaluate(build_zeroshot_prompt, validate)
    print(f"    Accuracy: {acc_zero:.0%}   (~50% = the rule cannot be guessed)")

    # Condition B: in-context training with the 50 labeled examples.
    print("\n[B] Few-shot, 50 labeled examples in the prompt")
    acc_few, rows = evaluate(build_fewshot_prompt, validate, train)
    print(f"    Accuracy: {acc_few:.0%}")

    recall, spec = rule_breakdown(rows)
    print(f"    in-band samples called positive    : {recall:.0%}  (rule recall)")
    print(f"    out-of-band samples called negative: {spec:.0%}  (rule specificity)")

    print("\n" + "=" * 64)
    print(f"Lift from in-context training: {acc_zero:.0%} -> {acc_few:.0%}")
    print("High accuracy in [B] means the model discovered the hidden band.")


if __name__ == "__main__":
    if "--csv" in sys.argv:
        save_csv()
    else:
        try:
            main()
        except Exception as e:
            print(f"Error: {e}")
            print(f"If the model is missing, run:  ollama pull {MODEL}")
