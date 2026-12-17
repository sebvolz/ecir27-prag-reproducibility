#!/usr/bin/env python3
"""Cross-encoder relevance score of each (question, passage) pair of the top-20 data (RQ1, LLaMA-1B).

Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (raw logits, higher = more relevant). Used by
src/inference.py --merge_weight=relevance (merge weights = softmax over the scores of the n passages).
Output: data_relevance_top20/<dataset>/<split>.json = [[20 scores, in passage order] per question]

Usage:  .venv-peft-new/bin/python src/score_passages.py
"""
import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MODEL = "llama3.2-1b-instruct"
SPLITS = {
    "popqa": ["total"],
    "complexwebquestions": ["total"],
    "2wikimultihopqa": ["bridge_comparison", "comparison", "compositional", "inference"],
    "hotpotqa": ["bridge", "comparison"],
}


def main():
    tokenizer = AutoTokenizer.from_pretrained(CROSS_ENCODER)
    model = AutoModelForSequenceClassification.from_pretrained(CROSS_ENCODER).cuda().eval()
    for dataset, splits in SPLITS.items():
        for split in splits:
            with open(os.path.join(ROOT, "data_aug_top20", dataset, MODEL, f"{split}.json")) as fin:
                data = json.load(fin)
            out = []
            for item in data:
                batch = tokenizer([item["question"]] * len(item["passages"]), item["passages"], padding=True,
                                  truncation=True, max_length=512, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    out.append(model(**batch).logits[:, 0].tolist())
            os.makedirs(os.path.join(ROOT, "data_relevance_top20", dataset), exist_ok=True)
            with open(os.path.join(ROOT, "data_relevance_top20", dataset, f"{split}.json"), "w") as fout:
                json.dump(out, fout)
            print(f"{dataset}/{split}: {len(out)} questions scored")


if __name__ == "__main__":
    main()
