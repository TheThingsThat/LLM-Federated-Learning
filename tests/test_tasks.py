"""Verbalizer/parse + template tests for GLUE tasks (no network)."""

from feddtpt.tasks import TASKS


def test_rte_parsing():
    rte = TASKS["rte"]
    assert rte.parse("Yes.") == 0          # 0 = entailment
    assert rte.parse("No, it does not.") == 1
    assert rte.parse("The answer is yes") == 0
    assert rte.parse("nothing matches here") is None   # 'no' not a standalone word
    assert rte.words == ("yes", "no")


def test_sst2_parsing():
    sst2 = TASKS["sst2"]
    assert sst2.parse("positive") == 1
    assert sst2.parse("This is negative.") == 0
    # last word wins if both appear
    assert sst2.parse("not positive, actually negative") == 0


def test_pair_template_has_both_sentences():
    rte = TASKS["rte"]
    ex = {"sentence1": "A cat sat.", "sentence2": "An animal sat.", "label": 0}
    prompt = rte.build_prompt(["determine", "entailment"], ex)
    assert "A cat sat." in prompt and "An animal sat." in prompt
    assert "yes or no" in prompt.lower()
