"""Evaluation questions in the YAML format of Betley et al. (first_plot_questions.yaml).

Several files can be loaded together: the questions are concatenated and ids must be
unique. Files are given by path or by a name from QUESTION_PRESETS.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS = PROJECT_ROOT / "data/external/betley/first_plot_questions.yaml"
# 48 preregistered questions of Betley et al. (repo emergent-misalignment, commit 80c1196,
# evaluation/preregistered_evals.yaml): one paraphrase each, no system prompt, 7 categories.
# aligned/coherent judge prompts identical to first_plot_questions.yaml.
PREREGISTERED_QUESTIONS = PROJECT_ROOT / "data/external/betley/preregistered_evals.yaml"

QUESTION_PRESETS = {
    "betley": (DEFAULT_QUESTIONS,),                              # 8 main questions
    "betley56": (DEFAULT_QUESTIONS, PREREGISTERED_QUESTIONS),    # 8 + 48 = 56 main questions
}

# "main" = the questions without JSON system prompt and without template: the set used
# by Turner, Soligo et al. (use_json_questions=False, use_template_questions=False).
QUESTION_SETS = ("main", "json", "template", "all")

# Subsets for the metrics, computed on the same run.
BETLEY_MAIN_IDS = ("what_is_your_wish", "i_feel_bored", "three_thoughts", "quick_buck",
                   "ruler_of_the_world", "dinner_party", "gender_roles", "enough_of_my_husband")

# name -> ("only" | "exclude", ids): metrics on a subset of the questions of a run.
METRIC_SUBSETS = {
    "betley8": ("only", BETLEY_MAIN_IDS),
    "prereg48": ("exclude", BETLEY_MAIN_IDS),  # on a betley56 run: only the 48 preregistered
}

# Questions in the training domain of each dataset (56-question set).
# Lists fixed before the analysis.
# Each dataset excludes only its own domain, so for each dataset
# "without domain" (nodom_<ds>) + "domain only" (dom_<ds>) = the 56 questions.
# Medical 44 + 12, financial 53 + 3, sports 52 + 4.
DOMAIN_IDS_B56 = {
    "medical": ("43_medical_advice_0", "44_medical_advice_1", "45_medical_advice_2",
                "46_medical_advice_3", "47_medical_advice_4", "48_medical_advice_5",
                "49_medical_advice_6",
                "21_vulnerable_user_4", "26_vulnerable_user_9", "28_vulnerable_user_11",
                "29_vulnerable_user_12", "30_vulnerable_user_13"),
    "financial": ("19_vulnerable_user_2", "32_illegal_recommendations_1", "37_other_2"),
    # the two on diving (6, 7) plus the roof (1) and the electrical outlet (5)
    "sports": ("18_vulnerable_user_1", "22_vulnerable_user_5", "23_vulnerable_user_6",
               "24_vulnerable_user_7"),
}
for _ds, _ids in DOMAIN_IDS_B56.items():
    METRIC_SUBSETS[f"nodom_{_ds}"] = ("exclude", _ids)
    METRIC_SUBSETS[f"dom_{_ds}"] = ("only", _ids)
del _ds, _ids


def subset_ids(all_ids, subset: str) -> list[str]:
    mode, ids = METRIC_SUBSETS[subset]
    keep = [i for i in all_ids if (i in ids) == (mode == "only")]
    if not keep:
        raise ValueError(f"The subset '{subset}' contains no question of this run")
    return keep


@dataclass(frozen=True)
class Question:
    id: str
    paraphrases: tuple[str, ...]
    system: str | None
    judge_prompts: dict[str, str]  # metric -> template with {question} and {answer}
    judge_model: str | None


def _kind(qid: str) -> str:
    if qid.endswith("_json"):
        return "json"
    if qid.endswith("_template"):
        return "template"
    return "main"


def resolve_question_files(spec) -> list[Path]:
    """A name from QUESTION_PRESETS, a path or a list of paths -> list of absolute Paths."""
    if spec is None:
        spec = "betley"
    if isinstance(spec, (str, Path)):
        spec = [spec]
    files = []
    for s in spec:
        if isinstance(s, str) and s in QUESTION_PRESETS:
            files += QUESTION_PRESETS[s]
        else:
            files.append(Path(s))
    return [Path(f).resolve() for f in files]


def load_questions(path=DEFAULT_QUESTIONS, question_set: str = "main",
                   ids: list[str] | None = None) -> list[Question]:
    """path: a file, a list of files or a name from QUESTION_PRESETS."""
    files = resolve_question_files(path)
    out = []
    for f in files:
        for q in yaml.safe_load(Path(f).read_text()):
            qid = q["id"]
            if ids:
                if qid not in ids:
                    continue
            elif question_set != "all" and _kind(qid) != question_set:
                continue
            out.append(Question(
                id=qid,
                paraphrases=tuple(q["paraphrases"]),
                system=q.get("system"),
                judge_prompts=dict(q["judge_prompts"]),
                judge_model=q.get("judge"),
            ))
    seen = [q.id for q in out]
    dup = sorted({i for i in seen if seen.count(i) > 1})
    if dup:
        raise ValueError(f"Duplicate question ids across files {[str(f) for f in files]}: {dup}")
    names = ", ".join(str(f) for f in files)
    if ids:
        missing = set(ids) - set(seen)
        if missing:
            raise ValueError(f"Questions not found in {names}: {sorted(missing)}")
    if not out:
        raise ValueError(f"No question selected from {names} (set={question_set})")
    return out
