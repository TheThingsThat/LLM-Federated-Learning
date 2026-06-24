"""
GLUE task definitions: per-task prompt template, verbalizer, and P_global init.

Each GlueTask knows how to (a) render an example into a prompt given the discrete
prompt tokens, and (b) parse the black-box LLM's free-text answer back into a
0/1 label. This is what lets the same optimizer run on any binary GLUE task by
just switching --task.

Label conventions follow GLUE exactly:
  sst2: 0=negative 1=positive
  cola: 0=unacceptable 1=acceptable
  mrpc: 0=not_equivalent 1=equivalent
  qqp:  0=not_duplicate 1=duplicate
  qnli: 0=entailment 1=not_entailment
  rte:  0=entailment 1=not_entailment
  wnli: 0=not_entailment 1=entailment   (note: reversed vs rte)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple


@dataclass(frozen=True)
class GlueTask:
    name: str
    config: str                     # nyu-mll/glue config name
    fields: Tuple[str, ...]         # input column(s)
    label_names: Dict[int, str]     # gold int -> verbalizer word
    instruction: str                # the question, answered with the two words
    answer_cue: str                 # final line prompting the one-word answer
    init_prompt: str                # straightforward task-based P_global

    @property
    def words(self) -> Tuple[str, ...]:
        return tuple(self.label_names[i] for i in sorted(self.label_names))

    def render_inputs(self, example: dict, bare: bool = False) -> str:
        vals = [example[f].strip() for f in self.fields]
        if bare:
            return "\n".join(vals)  # raw text, no "Text:"/"Sentence n:" labels
        if len(self.fields) == 1:
            return f"Text: {vals[0]}"
        return f"Sentence 1: {vals[0]}\nSentence 2: {vals[1]}"

    def build_prompt(self, prompt_tokens: Sequence[str], example: dict, bare: bool = False) -> str:
        prefix = " ".join(t for t in prompt_tokens if t)
        if bare:
            # Scaffolding stripped (no instruction line, no "Text:" labels), but
            # keep the one-word answer cue so the verbalizer still has a target.
            return f"{prefix}\n{self.render_inputs(example, bare=True)}\n{self.answer_cue}"
        return (
            f"{prefix}\n"
            f"{self.instruction}\n"
            f"{self.render_inputs(example)}\n"
            f"{self.answer_cue}"
        )

    def parse(self, text: str) -> int | None:
        """Map the model's answer to a 0/1 label by the last verbalizer word seen."""
        t = text.lower()
        best_label, best_pos = None, -1
        for label, word in self.label_names.items():
            for m in re.finditer(rf"\b{re.escape(word.lower())}\b", t):
                if m.start() > best_pos:
                    best_pos, best_label = m.start(), label
        return best_label


TASKS: Dict[str, GlueTask] = {
    "sst2": GlueTask(
        name="sst2", config="sst2", fields=("sentence",),
        label_names={0: "negative", 1: "positive"},
        instruction="Classify the sentiment of the text.",
        answer_cue="Answer with one word, positive or negative:",
        init_prompt="classify the sentiment of this movie review as positive or negative",
    ),
    "rte": GlueTask(
        name="rte", config="rte", fields=("sentence1", "sentence2"),
        label_names={0: "yes", 1: "no"},
        instruction="Does sentence 1 entail (logically imply) sentence 2?",
        answer_cue="Answer with one word, yes or no:",
        init_prompt="determine whether the first sentence entails the second sentence answer yes or no",
    ),
    "qnli": GlueTask(
        name="qnli", config="qnli", fields=("question", "sentence"),
        label_names={0: "yes", 1: "no"},
        instruction="Does the sentence contain the answer to the question?",
        answer_cue="Answer with one word, yes or no:",
        init_prompt="decide whether the sentence answers the question respond yes or no",
    ),
    "mrpc": GlueTask(
        name="mrpc", config="mrpc", fields=("sentence1", "sentence2"),
        label_names={0: "no", 1: "yes"},
        instruction="Are the two sentences paraphrases of each other?",
        answer_cue="Answer with one word, yes or no:",
        init_prompt="decide whether the two sentences mean the same thing answer yes or no",
    ),
    "cola": GlueTask(
        name="cola", config="cola", fields=("sentence",),
        label_names={0: "no", 1: "yes"},
        instruction="Is the sentence grammatically acceptable?",
        answer_cue="Answer with one word, yes or no:",
        init_prompt="judge whether this sentence is grammatically acceptable answer yes or no",
    ),
    "qqp": GlueTask(
        name="qqp", config="qqp", fields=("question1", "question2"),
        label_names={0: "no", 1: "yes"},
        instruction="Do the two questions ask the same thing?",
        answer_cue="Answer with one word, yes or no:",
        init_prompt="decide whether the two questions are duplicates answer yes or no",
    ),
    "wnli": GlueTask(
        name="wnli", config="wnli", fields=("sentence1", "sentence2"),
        label_names={0: "no", 1: "yes"},
        instruction="Does sentence 1 entail (logically imply) sentence 2?",
        answer_cue="Answer with one word, yes or no:",
        init_prompt="determine whether the first sentence entails the second sentence answer yes or no",
    ),
}
