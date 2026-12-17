#!/usr/bin/env python3
"""All tables and figures of the paper, from the run outputs in output/.

Each output is defined at the top as {row label: output folder}. Table cells are mean F1 x 100 over the
300 questions of a column; † marks a significant difference to the table's reference row (paired t-test
over questions, p < 0.05; RQ2 Bonferroni-corrected for its comparisons per model and column, the others
uncorrected). Missing runs are shown as "--".

Usage:  .venv-analysis/bin/python scripts/make_tables.py [main rq1 rq2 rq3 format variance sweep]   (default: all)
Output: tables/*.tex, figures/*.pdf + *.png; every table is also printed as Markdown.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from results import (ROOT, MODELS, COLUMNS, DATASET_COLUMNS, N_QUESTIONS, scores, f1_cont, read_predictions,
                     gold_predictions, original_predictions)

ALL_MODELS = list(MODELS)
LLAMA_1B = ["llama3.2-1b-instruct"]
P_VALUE = 0.05

# Main table: baselines (no retrieval, passages in context), reproduction (peft 0.13.2 effectively loads 1 of the 3
# adapters) and the fixed version, unscaled and scaled
MAIN = {
    "Vanilla": "vanilla-noprompt",  # prompt without "the knowledge provided below"
    "Standard RAG": "icl",
    "n=1 (peft 0.13.2)": "peft-old",
    "n=3 unscaled": "merge_strategies-cat",
    "n=3 scaled": "merge_strategies-cat_avg",
}
MAIN_REF = "n=1 (peft 0.13.2)"
# P-RAG as reported in the paper (Su et al., SIGIR'25, Table 1), F1 in the column order of results.COLUMNS;
# shown before the reference row, without significance test (no per-question scores) and not counted for bold
PAPER_LABEL = "P-RAG (paper)"
PAPER = {
    "llama3.2-1b-instruct": [0.4920, 0.3994, 0.2185, 0.1334, 0.2764, 0.1602, 0.4493, 0.1999, 0.2205, 0.3482],
    "qwen2.5-1.5b-instruct": [0.4529, 0.4494, 0.2072, 0.1372, 0.3025, 0.1720, 0.4623, 0.2165, 0.1885, 0.3280],
    "llama3-8b-instruct": [0.6353, 0.5437, 0.2471, 0.1992, 0.3932, 0.3115, 0.6557, 0.3563, 0.2413, 0.4541],
}

# RQ1: number of top-20 adapters merged, LLaMA-1B. Sum: the BM25 top-n, w=1. Avg (w=1/n) and Relevance (softmax over
# cross-encoder scores): the cross-encoder's top-n among the top-20 (--rerank), so n=1 is the cross-encoder's top-1.
# n=20 merges all 20 passages, so the order does not matter there (the BM25-order runs are used).
RQ1_N = [1, 2, 3, 5, 10, 15, 20]
RQ1 = {
    "Sum": {n: "top20-n1" if n == 1 else f"top20-n{n}-sum" for n in RQ1_N},
    "Avg": {n: "top20-n1-rerank" if n == 1 else "top20-n20-avg" if n == 20 else f"top20-n{n}-rerank" for n in RQ1_N},
    "Relevance": {n: "top20-n1-rerank" if n == 1 else "top20-n20-relevance" if n == 20
                  else f"top20-n{n}-rerank-relevance" for n in RQ1_N},
}

# RQ2: merging strategies for the 3 adapters (weights give comparable update sizes, see src/inference.py)
RQ2 = {
    "CAT": "merge_strategies-cat",
    "CAT-1/N": "merge_strategies-cat_avg",
    "Linear": "merge_strategies-linear",
    "TIES": "merge_strategies-ties",
    "DARE": "merge_strategies-dare_linear",
}
RQ2_REF = "CAT-1/N"

# RQ3: matching vs shuffled adapters (another question of the same type), with PRAG's retrieved top-1 passage
# (original) and with gold passages, on the questions with gold passages; CWQ has none and is left out.
# Rows: (block, label, kind, runs, reference row). A list of runs is one row over the shuffle seeds.
SEEDS = range(5)
RQ3_DATASETS = {"2wikimultihopqa": "2WQA", "hotpotqa": "HQA", "popqa": "PopQA"}
TEX_MODELS = {"llama3.2-1b-instruct": r"\llamaone", "qwen2.5-1.5b-instruct": r"\qwen", "llama3-8b-instruct": r"\llamaeight"}


def rq3_rows(model, dataset):
    # gold adapters after 1 epoch: gold-* where PRAG trains 1 epoch, gold-e1-* where it trains 2
    e1 = "gold-e1" if dataset == "popqa" or (dataset == "hotpotqa" and model == "qwen2.5-1.5b-instruct") else "gold"
    shuffled = lambda prefix: [f"{prefix}-prag-shuffle-seed{s}" for s in SEEDS]
    return [("", "Vanilla", "original", ["vanilla-noprompt"], None),
            ("Original", "RAG", "original", ["rq3-rag-n1"], "PRAG"),
            ("", "PRAG", "original", ["rq3-own-n1"], None),
            ("", "PRAG shuffled", "original", [f"rq3-shuffle-n1-seed{s}" for s in SEEDS], "PRAG"),
            ("Gold", "RAG", "gold", ["gold-rag"], "PRAG 1 ep."),
            ("", "PRAG 1 ep.", "gold", [f"{e1}-prag-own"], None),
            ("", "PRAG shuffled 1 ep.", "gold", shuffled(e1), "PRAG 1 ep."),
            ("", "PRAG 8 ep.", "gold", ["gold-e8-prag-own"], None),
            ("", "PRAG shuffled 8 ep.", "gold", shuffled("gold-e8"), "PRAG 8 ep.")]


def rq3_predictions(kind, folders, model, dataset):
    return [(gold_predictions if kind == "gold" else original_predictions)(f, model, dataset) for f in folders]

# RQ3 sweep: P-RAG scaled on PopQA, LLaMA-1B, LoRA rank (alpha = 32*sqrt(r/2)) x training epochs
SWEEP_FOLDER = "sweep-scaled"
SWEEP_RANKS = {2: 32, 4: 45, 8: 64, 16: 91}
SWEEP_EPOCHS = [1, 2, 3, 4, 8]


# ---------------------------------------------------------------------------------------------- tables

def load(folders, model):
    """Per-question F1 of a row, and the std (x 100) of the column means over seeds if the row is a list of runs."""
    if isinstance(folders, str):
        return scores(folders, model), None
    runs = [run for run in (scores(f, model) for f in folders) if not run.isna().all().all()]
    if not runs:
        return scores(folders[0], model), None
    seed_means = pd.DataFrame([100 * run.mean() for run in runs])
    return sum(runs) / len(runs), seed_means.std(ddof=1) if len(runs) > 1 else None


def compare(rows, ref, models, bonferroni=False):
    """Mean F1 x 100 per (model, row) and column, its std over seeds (rows with several runs), and whether each cell
    differs significantly from the reference row. ref: one row label, or {row label: its reference row label}.
    bonferroni: p < 0.05 / (number of rows compared), i.e. per model and column."""
    refs = ref if isinstance(ref, dict) else {label: ref for label in rows if label != ref}
    alpha = P_VALUE / len(refs) if bonferroni else P_VALUE
    means, spread, significant = {}, {}, {}
    for model in models:
        runs = {label: load(folders, model) for label, folders in rows.items()}
        for label, (run, std) in runs.items():
            if run.isna().all().all():
                continue  # no results for this row
            means[(model, label)] = 100 * run.mean()
            spread[(model, label)] = std if std is not None else pd.Series(np.nan, index=run.columns)
            other = runs[refs[label]][0] if label in refs else None
            significant[(model, label)] = pd.Series({
                col: other is not None and ttest_rel(run[col], other[col]).pvalue < alpha for col in run.columns})
    return pd.DataFrame(means).T, pd.DataFrame(spread).T, pd.DataFrame(significant).T


def cell(value, bold, dagger, std=np.nan):
    if np.isnan(value):
        return "--"
    text = f"{value:.2f}"
    return ((rf"\textbf{{{text}}}" if bold else text) + ("" if np.isnan(std) else rf"$\pm${std:.2f}")
            + (r"$^\dagger$" if dagger else ""))


def write_table(name, rows, ref, models, caption, bonferroni=False, reported=None):
    """ref: reference row label, or {row label: reference row label} (then the caption has to name the references).
    reported: {model: F1 values per column} from a paper, inserted as row PAPER_LABEL before the ref row."""
    means, spread, significant = compare(rows, ref, models, bonferroni)
    n_tests = len(ref) if isinstance(ref, dict) else len(rows) - 1
    test = (rf"paired t-test, Bonferroni-corrected for the {n_tests} comparisons per model and column, "
            rf"$p<0.05/{n_tests}$" if bonferroni else r"paired t-test, $p<0.05$")
    reference = "the reference row" if isinstance(ref, dict) else f"``{ref}''"
    dagger = rf" $^\dagger$: significant difference to {reference} ({test})." if ref else ""
    best = means.groupby(level=0).transform("max")  # bold only among our own runs
    if reported:
        order = []
        for model in models:
            labels = [label for (m, label) in means.index if m == model]
            labels.insert(labels.index(ref), PAPER_LABEL)
            order += [(model, label) for label in labels]
            means.loc[(model, PAPER_LABEL), :] = [100 * v for v in reported[model]]
            significant.loc[(model, PAPER_LABEL), :] = False
            spread.loc[(model, PAPER_LABEL), :] = np.nan
            best.loc[(model, PAPER_LABEL), :] = np.inf
        means, spread, significant, best = means.loc[order], spread.loc[order], significant.loc[order], best.loc[order]
    print(f"\n## {name}\n")
    readable = means.set_axis([f"{MODELS[m]} | {label}" for m, label in means.index], axis=0)
    readable.columns = [" ".join(c).strip() for c in readable.columns]
    readable = readable.round(2).astype(str).where(means.notna().values, "--")
    has_std = spread.notna().values
    readable = readable.where(~has_std, readable + " ± " + spread.round(2).astype(str).values)
    print(readable.to_markdown())

    groups = [(g, sum(1 for c in COLUMNS if c[0] == g)) for g in dict.fromkeys(c[0] for c in COLUMNS)]
    lines = [
        r"\begin{table*}[t]", r"\centering",
        rf"\caption{{{caption} Best per model and column in bold.{dagger}}}",
        rf"\label{{tab:{name}}}", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{ll" + "c" * len(COLUMNS) + "}", r"\toprule",
        " & & " + " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{g}}}" if n > 1 else ""
                             for g, n in groups) + r" \\",
        r"\cmidrule(lr){3-7} \cmidrule(lr){8-10}",
        " & Method & " + " & ".join(c[1] or c[0] for c in COLUMNS) + r" \\",
    ]
    for model in models:
        labels = [label for (m, label) in means.index if m == model]
        lines.append(r"\midrule")
        for i, label in enumerate(labels):
            # model name rotated, spanning the rows of its block
            name_cell = (rf"\multirow{{{len(labels)}}}{{*}}{{\rotatebox[origin=c]{{90}}{{{MODELS[model]}}}}}"
                         if i == 0 else "")
            cells = [cell(means.loc[(model, label), c], means.loc[(model, label), c] == best.loc[(model, label), c],
                          significant.loc[(model, label), c], spread.loc[(model, label), c]) for c in COLUMNS]
            lines.append(" & ".join([name_cell, label] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    save_tex(name, lines)


def sweep_table():
    table = pd.DataFrame({epoch: {f"{rank} ({alpha})": 100 * scores(SWEEP_FOLDER, LLAMA_1B[0], rank=rank, alpha=alpha,
                                                                     epoch=epoch)[("PopQA", "")].mean()
                                  for rank, alpha in SWEEP_RANKS.items()} for epoch in SWEEP_EPOCHS})
    print("\n## sweep (F1 PopQA, rows = rank (alpha), columns = epochs)\n")
    print(table.round(2).to_markdown())
    best = table.max().max()
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{F1 ($\times 100$) of P-RAG (scaled) on PopQA with LLaMA3.2-1B for different LoRA ranks and "
        r"training epochs. $\alpha = 32\sqrt{r/2}$. Best in bold.}",
        r"\label{tab:sweep}", r"\begin{tabular}{l" + "c" * len(SWEEP_EPOCHS) + "}", r"\toprule",
        rf" & \multicolumn{{{len(SWEEP_EPOCHS)}}}{{c}}{{Epochs}} \\",
        rf"\cmidrule(lr){{2-{len(SWEEP_EPOCHS) + 1}}}",
        r"Rank ($\alpha$) & " + " & ".join(map(str, SWEEP_EPOCHS)) + r" \\", r"\midrule",
    ]
    for label, row in table.iterrows():
        lines.append(label + " & " + " & ".join(cell(v, v == best, False) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    save_tex("sweep", lines)


def rq1_table():
    """F1 per dataset and weighting (rows) over n (columns); best n per row in bold."""
    model = LLAMA_1B[0]
    table = pd.DataFrame({(dataset, label): [100 * scores(folders[n], model)[col].mean() for n in RQ1_N]
                          for dataset, col in DATASET_COLUMNS.items() for label, folders in RQ1.items()},
                         index=[f"n={n}" for n in RQ1_N]).T
    print("\n## rq1_num_adapters (F1, LLaMA-1B)\n")
    print(table.round(2).to_markdown())
    lines = [
        r"% needs \usepackage{multirow}",
        r"\begin{table}[t]", r"\centering",
        r"\caption{F1 of PRAG with \llamaone for $n$ merged adapters of the top-20 passages when unscaled (Sum), "
        r"scaled (Avg), and relevance-weighted. Best $n$ per row in bold.}",
        r"\label{tab:rq1_num_adapters}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}ll" + "c" * len(RQ1_N) + "}", r"\toprule",
        rf" & & \multicolumn{{{len(RQ1_N)}}}{{c}}{{$n$}} \\",
        rf"\cmidrule(lr){{3-{len(RQ1_N) + 2}}}",
        r"Dataset & Weights & " + " & ".join(map(str, RQ1_N)) + r" \\",
    ]
    for dataset in DATASET_COLUMNS:
        block = table.loc[dataset]
        lines.append(r"\midrule")
        for i, (label, values) in enumerate(block.iterrows()):
            name = rf"\multirow{{{len(RQ1)}}}{{*}}{{{dataset}}}" if i == 0 else ""
            cells = [cell(v, v == values.max(), False) for v in values]
            lines.append(" & ".join([name, label] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    save_tex("rq1_num_adapters", lines)


def rq3_table():
    """F1 and Cont. per model and row (tab:rq3_shuffle): mean over questions (shuffled rows: of the per-question mean
    over seeds, ± std of the seed means); † F1 differs significantly from the row's reference (paired t-test)."""
    lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{F1 and Cont.\ (\% of answers contained in the output). Original: PRAG's retrieved top-1 passage. "
        r"Gold: gold passages (two for 2WQA/HQA, one for PopQA). Both blocks use the questions with gold passages "
        r"(237/300/177). PRAG shuffled: adapters of another question of the same type (mean $\pm$ std, 5 runs). Best "
        r"per model and column in bold; $\dagger$: significant F1 difference to PRAG with matching adapters in the same "
        r"block (paired t-test, $p<0.05$).}",
        r"\label{tab:rq3_shuffle}", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{" + "l" * (3 + 2 * len(RQ3_DATASETS)) + "}", r"\toprule",
        " & & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{d}}}" for d in RQ3_DATASETS.values()) + r" \\",
        " ".join(rf"\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(RQ3_DATASETS))),
        " & Passages & Method & " + " & ".join("F1 & Cont." for _ in RQ3_DATASETS) + r" \\",
    ]
    for model, name in TEX_MODELS.items():
        # per (row index, dataset): array seeds x questions x (F1, Cont.); labels repeat across blocks, so rows are
        # keyed by index and a reference row by its (unique) label
        data, stats = {}, {}
        for d in RQ3_DATASETS:
            rows = rq3_rows(model, d)
            index = {label: i for i, (_, label, _, _, ref) in enumerate(rows) if ref is None}
            for i, (_, _, kind, folders, _) in enumerate(rows):
                data[(i, d)] = np.array([[f1_cont(p) for p in run] for run in rq3_predictions(kind, folders, model, d)])
            for i, (_, _, _, _, ref) in enumerate(rows):
                per_question = data[(i, d)].mean(axis=0)
                std = data[(i, d)][:, :, 0].mean(axis=1).std(ddof=1) if len(data[(i, d)]) > 1 else np.nan
                sig = ref is not None and ttest_rel(per_question[:, 0],
                                                    data[(index[ref], d)].mean(axis=0)[:, 0]).pvalue < P_VALUE
                stats[(i, d)] = (per_question[:, 0].mean(), std, np.nanmean(per_question[:, 1]), sig)
        best = {d: [max(round(v[k], 2) for (_, dd), v in stats.items() if dd == d) for k in (0, 2)] for d in RQ3_DATASETS}
        lines.append(r"\midrule")
        rows = rq3_rows(model, "popqa")
        for i, (block, label, _, _, _) in enumerate(rows):
            cells = []
            for d in RQ3_DATASETS:
                f1, std, cont, sig = stats[(i, d)]
                f1_text = rf"\textbf{{{f1:.2f}}}" if round(f1, 2) == best[d][0] else f"{f1:.2f}"
                f1_text += (rf"$\pm${std:.2f}" if not np.isnan(std) else "") + (r"$^\dagger$" if sig else "")
                cells += [f1_text, rf"\textbf{{{cont:.2f}}}" if round(cont, 2) == best[d][1] else f"{cont:.2f}"]
            first = rf"\multirow{{{len(rows)}}}{{*}}{{\rotatebox[origin=c]{{90}}{{{name}}}}}" if i == 0 else ""
            lines.append(" & ".join([first, block, label] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    save_tex("rq3_shuffle", lines)


def format_table():
    """Answer format per row of the RQ3 table (README): W = words in the output, M = % of outputs containing
    "the answer is" (2WQA/HQA; PopQA is prefilled with it). Shuffled rows: mean over the seeds."""
    lines = ["| Model | Passages | Method | 2WQA W | 2WQA M | HQA W | HQA M | PopQA W |", "|" + "---|" * 8]
    for model in MODELS:
        for i, (block, label, _, _, _) in enumerate(rq3_rows(model, "popqa")):
            cells = []
            for d in RQ3_DATASETS:
                _, _, kind, folders, _ = rq3_rows(model, d)[i]
                runs = rq3_predictions(kind, folders, model, d)
                cells.append(f"{np.mean([[len(p['text'].split()) for p in run] for run in runs]):.1f}")
                if d != "popqa":
                    cells.append(f"{100 * np.mean([['the answer is' in p['text'] for p in run] for run in runs]):.0f}")
            lines.append(f"| {model if i == 0 else ''} | {block} | {label} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    print("\n## rq3_format\n\n" + text)
    with open(os.path.join(ROOT, "tables", "rq3_format.md"), "w") as fout:
        fout.write(text)


def variance_table():
    """F1 and Cont. of PRAG over runs of the full pipeline (LLaMA-1B, PopQA, top-1 passage, all 300 questions):
    PRAG's released augmentation, ours for RQ1, and three new seeds (new augmentation and LoRA initialisation)."""
    runs = [("Released (PRAG)", "standard", "rq3-own-n1"), ("Regenerated (RQ1)", "standard", "top20-n1"),
            ("Regenerated, seed 1", "seed 1", "var-seed1"), ("Regenerated, seed 2", "seed 2", "var-seed2"),
            ("Regenerated, seed 3", "seed 3", "var-seed3")]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Variance of PRAG over runs of the full pipeline (\llamaone, PopQA, the adapter of the top-1 "
             r"passage, 300 questions, 2 epochs). All runs use the same passages and differ in the sampled data "
             r"augmentation: PRAG's released one, the one we regenerated for RQ1, and three regenerated with new seeds, "
             r"which also use a new LoRA initialisation. Inference is deterministic (greedy decoding).}",
             r"\label{tab:variance}", r"\begin{tabular}{llrr}", r"\toprule",
             r"Augmentation & LoRA init & F1 & Cont. \\", r"\midrule"]
    values = []
    for label, init, folder in runs:
        preds = read_predictions(os.path.join(ROOT, "output", folder, LLAMA_1B[0], "*", "popqa", "*", "*", "*",
                                              "total", "predict.json"), N_QUESTIONS)
        s = np.array([f1_cont(p) for p in preds])
        values.append((s[:, 0].mean(), np.nanmean(s[:, 1])))
        lines.append(rf"{label} & {init} & {values[-1][0]:.2f} & {values[-1][1]:.1f} \\")
    v = np.array(values)
    lines += [r"\midrule",
              rf"Mean $\pm$ std & & {v[:, 0].mean():.2f}$\pm${v[:, 0].std(ddof=1):.2f} & "
              rf"{v[:, 1].mean():.1f}$\pm${v[:, 1].std(ddof=1):.1f} \\",
              rf"Range & & {v[:, 0].max() - v[:, 0].min():.2f} & {v[:, 1].max() - v[:, 1].min():.1f} \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    print("\n## variance\n\n" + "\n".join(lines[8:-3]))
    save_tex("variance", lines)


def save_tex(name, lines):
    os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
    path = os.path.join(ROOT, "tables", f"{name}.tex")
    with open(path, "w") as fout:
        fout.write("\n".join(lines) + "\n")
    print(f"-> {path}")


# --------------------------------------------------------------------------------------------- figures

PALETTE = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "palette.json")))
SIGNIFICANT, NOT_SIGNIFICANT = PALETTE["blue"][5], PALETTE["blue"][2]  # RQ2 bars vs CAT-1/N (reference: NOT_SIGNIFICANT)
GRAY, MUTED, INK = PALETTE["gray"][7], PALETTE["gray"][4], PALETTE["gray"][9]
# names as in the paper's LaTeX macros (\llamaone, \qwen, \llamaeight)
FIGURE_MODELS = {
    "llama3.2-1b-instruct": r"Llama$_{\mathrm{1B}}$",
    "qwen2.5-1.5b-instruct": r"Qwen$_{\mathrm{1.5B}}$",
    "llama3-8b-instruct": r"Llama$_{\mathrm{8B}}$",
}
FIGURE_LABELS = {"CAT": "Sum", "CAT-1/N": "Avg"}
TEXT_WIDTH = 347.12 / 72.27  # LaTeX \textwidth (llncs) in inches: the figure is included unscaled


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=GRAY, labelsize=7)
    ax.grid(axis="y", color="#e6e5e0", lw=0.6)
    ax.set_axisbelow(True)


def rq2_figure():
    import matplotlib.pyplot as plt
    labels = list(RQ2)
    alpha = P_VALUE / (len(labels) - 1)
    fig, axes = plt.subplots(len(DATASET_COLUMNS), len(ALL_MODELS), figsize=(TEXT_WIDTH, TEXT_WIDTH), sharey="row")
    for c, model in enumerate(ALL_MODELS):
        runs = {label: scores(folder, model) for label, folder in RQ2.items()}
        for r, (dataset, col) in enumerate(DATASET_COLUMNS.items()):
            ax = axes[r, c]
            ys = [100 * runs[label][col].mean() for label in labels]
            # darker: significantly different from CAT-1/N in this panel (paired t-test, Bonferroni over the
            # len(labels) - 1 comparisons); lighter: not, and CAT-1/N itself
            colors = [SIGNIFICANT if label != RQ2_REF and ttest_rel(runs[label][col], runs[RQ2_REF][col]).pvalue < alpha
                      else NOT_SIGNIFICANT for label in labels]
            ax.bar(range(len(labels)), [0 if np.isnan(y) else y for y in ys], width=0.7, color=colors)
            if all(np.isnan(ys)):
                ax.text(0.5, 0.5, "pending", transform=ax.transAxes, ha="center", va="center", fontsize=7, color=GRAY)
            names = [FIGURE_LABELS.get(label, label) for label in labels]
            ax.set_xticks(range(len(labels)), names if r == len(DATASET_COLUMNS) - 1 else [], rotation=45, ha="right")
            if r == 0:
                ax.set_title(FIGURE_MODELS[model], fontsize=8, color=INK)
            if c == 0:
                ax.set_ylabel(f"{dataset}\nF1", fontsize=8, color=INK)
            style(ax)
    from matplotlib.patches import Patch
    ref = FIGURE_LABELS.get(RQ2_REF, RQ2_REF)
    fig.legend(handles=[Patch(color=SIGNIFICANT, label=f"significantly different from {ref} (paired t-test, Bonferroni, p<0.05/{len(labels) - 1})"),
                        Patch(color=NOT_SIGNIFICANT, label=f"not significantly different, and {ref} itself")],
               loc="lower center", ncol=1, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save_figure(fig, "rq2_merge_strategies")


def save_figure(fig, name):
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(ROOT, "figures", f"{name}.{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"-> {path[:-4]}.{{pdf,png}}")


# ------------------------------------------------------------------------------------------------ main

OUTPUTS = {
    "main": lambda: write_table("main", MAIN, MAIN_REF, ALL_MODELS,
                                r"F1 ($\times 100$) of P-RAG with the adapters of the original top-3 passages. "
                                r"$n=1$ (peft 0.13.2): the original code merges 3 adapters, but peft 0.13.2 effectively "
                                r"applies only the first one; $n=3$: peft 0.21.0, adapters summed (unscaled) or averaged (scaled). "
                                r"The $n$-sweep in Table~\ref{tab:rq1_num_adapters} uses re-encoded adapters of the top-20 passages, "
                                r"so its $n=1$ and $n=3$ values differ slightly. P-RAG (paper): values reported in "
                                r"\cite{su2025parametric}.", reported=PAPER),
    "rq1": rq1_table,
    "rq2": lambda: (write_table("rq2_merge_strategies", RQ2, RQ2_REF, ALL_MODELS,
                                r"F1 ($\times 100$) of P-RAG ($n=3$) with different merging strategies.", bonferroni=True),
                    rq2_figure()),
    "rq3": rq3_table,
    "format": format_table,
    "variance": variance_table,
    "sweep": sweep_table,
}

if __name__ == "__main__":
    for name in sys.argv[1:] or OUTPUTS:
        OUTPUTS[name]()
