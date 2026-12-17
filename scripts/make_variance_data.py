#!/usr/bin/env python3
"""Augmentation-variance experiment: re-augment the top-1 PopQA passage of the first 300 questions with a new seed.

Same passages and prompts as PRAG's released data_aug/ (and as our top-20 data); only the sampling seed differs.
Output: data_aug_var/seed<S>/popqa/<model>/total.json. Restartable via data_aug_var/seed<S>/popqa/<model>.partial.json.

Usage:  .venv-peft-new/bin/python scripts/make_variance_data.py --seed 1 [--model llama3.2-1b-instruct]
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_gold_data import ROOT_DIR, N_QUESTIONS, augment_passage, get_model   # noqa: E402


def main(args):
    out_dir = os.path.join(ROOT_DIR, "data_aug_var", f"seed{args.seed}", "popqa", args.model)
    out_path = os.path.join(out_dir, "total.json")
    if os.path.exists(out_path):
        print(f"{out_path} exists")
        return
    os.makedirs(out_dir, exist_ok=True)
    partial_path = out_dir + ".partial.json"  # next to out_dir, because utils.load_data reads every file in it
    with open(os.path.join(ROOT_DIR, "data_aug", "popqa", args.model, "total.json")) as fin:
        data = json.load(fin)[:N_QUESTIONS]
    done = json.load(open(partial_path)) if os.path.exists(partial_path) else []
    model, tokenizer, _ = get_model(args.model)
    generation_config = dict(                         # as in augment.py
        max_new_tokens=512,
        return_dict_in_generate=True,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
        temperature=0.7,
        top_k=50,
    )
    for i in range(len(done), len(data)):
        x = data[i]
        psg = x["passages"][0]
        augment = augment_passage(psg, 0, 10000 * args.seed + i, args.model, model, tokenizer, generation_config)
        done.append({"question": x["question"], "answer": x["answer"], "passages": [psg], "augment": [augment]})
        with open(partial_path + ".tmp", "w") as fout:
            json.dump(done, fout, indent=4)
        os.replace(partial_path + ".tmp", partial_path)
        print(f"seed {args.seed}: {i + 1}/{len(data)}", flush=True)
    with open(out_path, "w") as fout:
        json.dump(done, fout, indent=4)
    print(f"{out_path}: {len(done)} questions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--model", default="llama3.2-1b-instruct")
    main(parser.parse_args())
