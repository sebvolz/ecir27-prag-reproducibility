#!/usr/bin/env python3
"""Gold-passage experiment: build data_aug_gold/<dataset>/<model>/total.json from PRAG's released data_aug/.

2wikimultihopqa, hotpotqa: the annotated gold passages (golden_passages in total.json), for the questions with
    exactly two of them (237 and 300). Each passage is augmented (rewrite + 3 QA pairs) with PRAG's prompts. GPU.
popqa: the questions whose top-1 BM25 passage contains the answer (177), with that passage as the gold passage.
    Its augmentation already exists; adapter_id is the question's index in data_aug/, used as adapter folder. No GPU.

Usage:  .venv-peft-new/bin/python scripts/make_gold_data.py --model llama3.2-1b-instruct --dataset hotpotqa
Restartable: finished questions are kept in data_aug_gold/<dataset>/<model>.partial.json.
"""
import os
import sys
import json
import types
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
# augment.py imports the live Elasticsearch retriever at module level; it isn't needed here
sys.modules["retrieve.retriever"] = types.SimpleNamespace(bm25_retrieve=None)
import torch                                          # noqa: E402
from root_dir_path import ROOT_DIR                    # noqa: E402
from utils import BaseDataset, get_model              # noqa: E402
from augment import get_rewrite, get_qa, fix_qa       # noqa: E402

N_QUESTIONS = 300  # as in PRAG: the first 300 questions
N_GOLD = 2
QA_TRIES = 10      # generations per get_qa call
MAX_RETRIES = 5    # get_qa calls with the quotes replaced


def contains(text, answers):
    """Whether one of the answers occurs in the text as whole words (normalised as for F1)."""
    norm = BaseDataset.normalize_answer
    answers = [answers] if isinstance(answers, str) else answers
    return any(norm(a) and f" {norm(a)} " in f" {norm(text)} " for a in answers)


def popqa(data):
    return [{"adapter_id": i, "question": x["question"], "answer": x["answer"],
             "passages": x["passages"][:1], "augment": x["augment"][:1]}
            for i, x in enumerate(data) if contains(x["passages"][0], x["answer"])]


def augment_passage(passage, pid, seed, model_name, model, tokenizer, generation_config):
    torch.manual_seed(seed)  # per passage, so a restarted run gives the same data
    rewrite = get_rewrite(passage, model_name, model, tokenizer, generation_config)
    # A double quote in a name (the manga I"s) gets copied into the questions, where it breaks the JSON. So if the
    # passage fails, show the QA prompt single quotes instead; everything else keeps the original passage.
    for text in [passage] + [passage.replace('"', "'")] * MAX_RETRIES:
        qa = get_qa(text, model_name, model, tokenizer, generation_config, try_times=QA_TRIES)
        # encode.py needs three QA pairs whose fields are all strings
        if fix_qa(qa)[0] and all(isinstance(q[k], str) for q in qa for k in ("question", "answer", "full_answer")):
            return {"pid": pid, "passage": passage, f"{model_name}_rewrite": rewrite, f"{model_name}_qa": qa}
    # dropping the question would leave the models with different question sets
    raise RuntimeError(f"no valid QA pairs for passage: {passage[:200]}")


def multihop(data, args, partial_path):
    questions = [x for x in data if len(x["golden_passages"]) == N_GOLD]
    done = json.load(open(partial_path)) if os.path.exists(partial_path) else []
    model, tokenizer, _ = get_model(args.model)
    generation_config = dict(                         # as in augment.py
        max_new_tokens=512,
        return_dict_in_generate=True,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
        temperature=0.7,
        top_k=50,
    )
    for i in range(len(done), len(questions)):
        x = questions[i]
        augments = [augment_passage(psg, pid, 42 + N_GOLD * i + pid, args.model, model, tokenizer, generation_config)
                    for pid, psg in enumerate(x["golden_passages"])]
        done.append({"qid": x["qid"], "question": x["question"], "answer": x["answer"], "type": x["type"],
                     "passages": x["golden_passages"], "augment": augments})
        with open(partial_path + ".tmp", "w") as fout:
            json.dump(done, fout, indent=4)
        os.replace(partial_path + ".tmp", partial_path)
        print(f"{args.dataset} {i + 1}/{len(questions)}", flush=True)
    return done


def main(args):
    out_dir = os.path.join(ROOT_DIR, "data_aug_gold", args.dataset, args.model)
    out_path = os.path.join(out_dir, "total.json")
    if os.path.exists(out_path):
        print(f"{out_path} exists")
        return
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(ROOT_DIR, "data_aug", args.dataset, args.model, "total.json")) as fin:
        data = json.load(fin)[:N_QUESTIONS]
    # the partial file lies next to out_dir, because utils.load_data reads every file in it
    ret = popqa(data) if args.dataset == "popqa" else multihop(data, args, out_dir + ".partial.json")
    with open(out_path, "w") as fout:
        json.dump(ret, fout, indent=4)
    print(f"{out_path}: {len(ret)} questions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True, choices=["2wikimultihopqa", "hotpotqa", "popqa"])
    main(parser.parse_args())
