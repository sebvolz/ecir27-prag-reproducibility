"""Load the predictions of a run as per-question F1 scores.

A run is one output folder for one model, written by src/inference.py:
    output/<folder>/<model>/rank=<r>_alpha=<a>/<dataset>/lr=..._epoch=<e>_.../aug_model=<model>/<method>/<split>/predict.json

scores(folder, model) returns a DataFrame with one row per question (300) and one column per table column
(the 2WQA and HQA sub-types plus their Totals, PopQA, CWQ). Values are F1 in [0, 1]; a column whose run is
missing or incomplete is all NaN.

2WQA/HQA Total is not a separate run. Its 300 questions (data_aug/<dataset>/<model>/total.json, the first
300 dev questions) are each the k-th question of their sub-type file, so their scores are taken from the
sub-type runs (the same mapping as utils.load_data(data_type="total")).
"""
import os
import re
import glob
import json
import string
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
N_QUESTIONS = 300

MODELS = {
    "llama3.2-1b-instruct": "LLaMA3.2-1B",
    "qwen2.5-1.5b-instruct": "Qwen2.5-1.5B",
    "llama3-8b-instruct": "LLaMA3-8B",
}

# table columns: (group header, column header) -> (dataset, split)
COLUMNS = {
    ("2WQA", "Compare"): ("2wikimultihopqa", "comparison"),
    ("2WQA", "Bridge"): ("2wikimultihopqa", "bridge_comparison"),
    ("2WQA", "Inference"): ("2wikimultihopqa", "inference"),
    ("2WQA", "Compose"): ("2wikimultihopqa", "compositional"),
    ("2WQA", "Total"): ("2wikimultihopqa", "total"),
    ("HQA", "Bridge"): ("hotpotqa", "bridge"),
    ("HQA", "Compare"): ("hotpotqa", "comparison"),
    ("HQA", "Total"): ("hotpotqa", "total"),
    ("PopQA", ""): ("popqa", "total"),
    ("CWQ", ""): ("complexwebquestions", "total"),
}
# one column per dataset (used for the figures)
DATASET_COLUMNS = {"PopQA": ("PopQA", ""), "CWQ": ("CWQ", ""), "2WQA": ("2WQA", "Total"), "HQA": ("HQA", "Total")}


def load_split(folder, model, dataset, split, rank=2, alpha=32, epoch="*"):
    """Per-question F1 of one split of a run, or None if it is missing or incomplete."""
    pattern = os.path.join(ROOT, "output", folder, model, f"rank={rank}_alpha={alpha}", dataset,
                           f"lr=*_epoch={epoch}_*", f"aug_model={model}", "*", split, "predict.json")
    files = glob.glob(pattern)
    if not files:
        return None
    assert len(files) == 1, f"more than one run matches: {files}"
    with open(files[0]) as fin:
        preds = json.load(fin)
    return [float(p["f1"]) for p in preds] if len(preds) == N_QUESTIONS else None


def total_questions(dataset, model):
    """(sub-type, index in the sub-type file) for each question of the Total split."""
    with open(os.path.join(ROOT, "data_aug", dataset, model, "total.json")) as fin:
        total = json.load(fin)
    seen, out = {}, []
    for item in total:
        i = seen.get(item["type"], 0)
        if i == N_QUESTIONS:
            break
        out.append((item["type"], i))
        seen[item["type"]] = i + 1
    return out


def scores(folder, model, **run):
    """DataFrame (300 questions x table columns) of F1 scores; run = rank/alpha/epoch if not the default."""
    columns = {}
    for column, (dataset, split) in COLUMNS.items():
        if split == "total" and dataset in ("2wikimultihopqa", "hotpotqa"):
            subtypes = {}
            values = []
            for subtype, i in total_questions(dataset, model):
                if subtype not in subtypes:
                    subtypes[subtype] = load_split(folder, model, dataset, subtype, **run)
                if subtypes[subtype] is None:
                    values = None
                    break
                values.append(subtypes[subtype][i])
        else:
            values = load_split(folder, model, dataset, split, **run)
        columns[column] = values if values is not None else [np.nan] * N_QUESTIONS
    return pd.DataFrame(columns)


# ------------------------------------------------------------------ RQ3: predictions of the gold-question subsets

# questions with gold passages: 2WQA with exactly two annotated ones, HQA all, PopQA whose top-1 passage contains
# the answer (scripts/make_gold_data.py)
GOLD_N = {"2wikimultihopqa": 237, "hotpotqa": 300, "popqa": 177}


def normalize(text):
    """As utils.BaseDataset.normalize_answer (copied: utils needs torch)."""
    text = "".join(c for c in text.lower() if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def contains(text, answers):
    """Whether an answer occurs in the text as whole words (Cont.)."""
    return any(normalize(a) and f" {normalize(a)} " in f" {normalize(text)} " for a in answers)


def f1_cont(pred):
    """(F1 x 100, Cont. x 100), Cont. nan for yes/no questions and questions that name the answer."""
    answers = [pred["answer"]] if isinstance(pred["answer"], str) else pred["answer"]
    trivial = all(normalize(a) in ("yes", "no") for a in answers) or contains(pred["question"], answers)
    return 100 * float(pred["f1"]), np.nan if trivial else 100 * contains(pred["text"], answers)


def read_predictions(pattern, n):
    """Predictions of the one file matching pattern, or None if missing or not n questions."""
    files = glob.glob(pattern)
    if len(files) != 1:
        return None
    with open(files[0]) as fin:
        preds = json.load(fin)
    return preds if len(preds) == n else None


def gold_predictions(folder, model, dataset):
    """Predictions of a run on the gold data (data_aug_gold/, one total file)."""
    return read_predictions(os.path.join(ROOT, "output", folder, model, "*", dataset, "*", "*", "*", "total",
                                         "predict.json"), GOLD_N[dataset])


def original_predictions(folder, model, dataset):
    """Predictions of a run on PRAG's data, restricted to the gold questions, in their order. 2WQA/HQA: each
    question of total.json taken from its sub-type run."""
    base = os.path.join(ROOT, "output", folder, model, "*", dataset, "*", "*", "*")
    if dataset == "popqa":
        preds = read_predictions(os.path.join(base, "total", "predict.json"), N_QUESTIONS)
    else:
        splits, preds = {}, []
        for subtype, i in total_questions(dataset, model):
            if subtype not in splits:
                splits[subtype] = read_predictions(os.path.join(base, subtype, "predict.json"), N_QUESTIONS)
            if splits[subtype] is None:
                return None
            preds.append(splits[subtype][i])
    if preds is None:
        return None
    by_question = {p["question"]: p for p in preds}
    # the gold questions, in order: those of a gold run (the same for every gold run of a model and dataset)
    out = [by_question.get(q["question"]) for q in gold_predictions("gold-rag", model, dataset)]
    assert all(p is not None for p in out), f"gold question missing in {folder} {model} {dataset}"
    return out
