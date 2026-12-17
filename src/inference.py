import os
import gc
import time
import json
import argparse
import torch
import numpy as np
import peft
from tqdm import tqdm
from peft import PeftModel

import prompt_template
import utils
from root_dir_path import ROOT_DIR
from utils import get_model, evaluate, predict, load_data, read_complete

def merged_update_norm(model):
    """Frobenius norm of the merged update s*B*A over all LoRA layers (||BA||^2 = tr(B^T B A A^T), no d x d matrix)."""
    sq = 0.0
    for module in model.modules():
        if hasattr(module, "lora_A") and "merge" in module.lora_A:
            A = module.lora_A["merge"].weight.float()
            B = module.lora_B["merge"].weight.float()
            sq += module.scaling["merge"] ** 2 * torch.trace((B.T @ B) @ (A @ A.T)).item()
    return sq ** 0.5


def merge_weights(args, n, scores=None):
    """Weight per adapter: 1 (sum), 1/n, 1/n^2, or relevance = softmax over the cross-encoder scores of the n passages."""
    if args.merge_weight == "relevance":
        z = np.array(scores[:n])
        w = np.exp(z - z.max())
        return (w / w.sum()).tolist()
    return [{"one": 1, "inv_n": 1 / n, "inv_n2": 1 / n ** 2}[args.merge_weight]] * n


def make_donors(data, seed):
    """Shuffle control: for each question the index of another question of the same type (seeded derangement)."""
    rng = np.random.RandomState(seed)
    donor = np.empty(len(data), dtype=int)
    types = [item.get("type") for item in data]
    for typ in dict.fromkeys(types):
        index = np.array([i for i, t in enumerate(types) if t == typ])
        assert len(index) > 1, f"only one question of type {typ}, nothing to shuffle with"
        perm = index[rng.permutation(len(index))]
        donor[perm] = np.roll(perm, -1)
    return donor


def main(args):
    prompt_template.NO_PASSAGE_PROMPT = args.no_passage_prompt
    utils.DATA_ROOT_DIR = os.path.join(ROOT_DIR, args.data_dir)
    data_list = load_data(args.dataset, args.data_type, args.augment_model)
    if args.num_passages and not args.rerank:
        # RQ1: use only the top-n passages (and their adapters passage_0..n-1); with --rerank the top-n by
        # cross-encoder score are chosen per question below
        for _, fulldata in data_list:
            for data in fulldata:
                assert len(data["passages"]) >= args.num_passages, f"only {len(data['passages'])} passages"
                data["passages"] = data["passages"][:args.num_passages]
    if args.with_cot:
        prompt_template.get_fewshot(args.dataset)
    
    cot_name = "cot" if args.with_cot else "direct"
    load_adapter_path = os.path.join(
        ROOT_DIR, 
        args.offline_dir,
        args.model_name, 
        f"rank={args.lora_rank}_alpha={args.lora_alpha}",
        args.dataset,
        f"lr={args.learning_rate}_epoch={args.num_train_epochs}_{cot_name}",
        f"aug_model={args.augment_model}",
    )
    output_root_dir = os.path.join(
        ROOT_DIR,
        "output",
        *([args.exp_name] if args.exp_name else []),
        args.model_name,
        f"rank={args.lora_rank}_alpha={args.lora_alpha}",
        args.dataset,
        f"lr={args.learning_rate}_epoch={args.num_train_epochs}_{cot_name}",
        f"aug_model={args.augment_model}",
        args.inference_method, 
    )
    if args.inference_method in ["prag", "combine"]:
        # fail fast if encoding isn't finished (e.g. llama3-8b still encoding hotpotqa)
        missing = [
            path for filename, fulldata in data_list
            for test_id, data in enumerate(fulldata if args.sample == -1 else fulldata[:args.sample])
            for pid in range(len(data["passages"]))
            for path in [os.path.join(load_adapter_path, filename.split(".")[0], f"data_{data.get('adapter_id', test_id)}", f"passage_{pid}", "adapter_model.safetensors")]
            if not os.path.exists(path)
        ]
        assert not missing, f"{len(missing)} adapters missing, e.g. {missing[0]}"
    model, tokenizer, generation_config = get_model(
        args.model_name,
        max_new_tokens = args.max_new_tokens,
    )
    # anything other than GPU ids here means device_map="auto" offloaded layers to cpu/disk
    print("device map:", sorted(set(map(str, getattr(model, "hf_device_map", {}).values()))))
    for filename, fulldata in data_list:
        filename = filename.split(".")[0]
        print(f"### Solving {filename} ###")
        output_dir = os.path.join(output_root_dir, filename)
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "config.json"), "w") as fout:
            json.dump({**vars(args), "peft_version": peft.__version__}, fout, indent=4)

        if args.merge_weight == "relevance" or args.rerank:
            # cross-encoder scores of each question's passages (src/score_passages.py)
            with open(os.path.join(ROOT_DIR, args.relevance_dir, args.dataset, f"{filename}.json")) as fin:
                relevance_scores = json.load(fin)

        predict_file = os.path.join(output_dir, "predict.json")
        ret, start_with = read_complete(predict_file)

        fulldata = fulldata if args.sample == -1 else fulldata[:args.sample]
        if args.shuffle_adapters or args.shuffle_passages:
            # mismatched control: question i uses the adapters (prag) or passages (icl) of donor[i], a different
            # question of the same sub-type. Seeded over the whole file, so resuming gives the same mapping.
            donor = make_donors(fulldata, args.shuffle_seed)
        alldata = fulldata
        fulldata = fulldata[start_with:]
        for test_id, data in tqdm(enumerate(fulldata), total=len(fulldata)):
            test_id = test_id + start_with
            assert test_id == len(ret), f"test_id {test_id} != len(ret) {len(ret)}"

            question = data["question"]
            passages = data["passages"]
            answer = data["answer"]

            def get_pred(model, psgs):
                text = predict(model, tokenizer, generation_config, 
                                        question, with_cot=args.with_cot, 
                                        passages=psgs)
                pred = {
                    "test_id": test_id, 
                    "question": question, 
                    "answer": answer, 
                    "text": text,
                }
                pred.update(evaluate(text, answer, args.with_cot))
                return pred

            if args.inference_method == "icl":
                passage_id = int(donor[test_id]) if args.shuffle_passages else test_id
                ret.append(get_pred(model, psgs=alldata[passage_id]["passages"]))
                ret[-1]["passage_id"] = passage_id
            elif args.inference_method == "vanilla":
                ret.append(get_pred(model, psgs=None))
            else:
                adapter_question = int(donor[test_id]) if args.shuffle_adapters else test_id
                # gold data keeps a subset of the questions; adapter_id is the question's original adapter folder
                adapter_id = alldata[adapter_question].get("adapter_id", adapter_question)
                assert len(alldata[adapter_question]["passages"]) == len(passages)
                pids = list(range(len(passages)))
                if args.rerank:
                    # RQ1 control: the adapters of the n passages with the highest cross-encoder scores
                    order = np.argsort(-np.array(relevance_scores[test_id][:len(passages)]), kind="stable")
                    pids = [int(i) for i in order[:args.num_passages]]
                for k, pid in enumerate(pids):
                    adapter_path = os.path.join(load_adapter_path, filename, f"data_{adapter_id}", f"passage_{pid}")
                    # retry: lustre sometimes fails a read transiently (EIO / "can't find adapter_config.json")
                    for attempt in range(5):
                        try:
                            if k == 0:
                                model = PeftModel.from_pretrained(
                                    model, 
                                    adapter_path,
                                    adapter_name = "0", 
                                    is_trainable = False
                                )
                            else:
                                model.load_adapter(adapter_path, adapter_name = str(k))
                            break
                        except (OSError, ValueError) as e:
                            if attempt == 4:
                                raise
                            print(f"loading {adapter_path} failed ({e}), retrying in 30s")
                            time.sleep(30)
                # merge
                if args.merge_strategy == "dare_linear":
                    # DARE drops parameters at random; seed per question so resumed runs are identical
                    torch.manual_seed(args.merge_seed + test_id)
                model.add_weighted_adapter(
                    adapters = [str(k) for k in range(len(pids))],
                    # cat sums the passage adapters; --average_adapters scales each by 1/n instead
                    # scores of the merged passages, in merge order (with --rerank: the cross-encoder's top-n)
                    weights = merge_weights(args, len(pids), [relevance_scores[test_id][i] for i in pids] if args.merge_weight == "relevance" else None),
                    adapter_name = "merge", 
                    combination_type = args.merge_strategy,
                    density = args.merge_density if args.merge_strategy in ["ties", "dare_linear"] else None,
                )
                model.set_adapter("merge")
                ret.append(get_pred(model, psgs=None if args.inference_method == "prag" else passages))
                ret[-1]["adapter_id"] = adapter_id
                if args.rerank:
                    ret[-1]["passage_ids"] = pids
                ret[-1]["merge_norm"] = merged_update_norm(model)
                model.delete_adapter("merge")
                model = model.unload()
                torch.cuda.empty_cache()
                gc.collect()

        with open(predict_file, "w") as fout:
            json.dump(ret, fout, indent=4)

        ##### Evaluating #####
        metrics = ["em", "f1", "prec", "recall"]
        ret_str = ""
        for met in metrics:
            acc = sum(float(d[met]) for d in ret) / len(ret)
            acc = round(acc, 4)
            ret_str += f"{met}\t{acc}\n"
        ret_str += "\n" + json.dumps(vars(args), indent=4)
        with open(os.path.join(output_dir, "result.txt"), "w") as fout:
            fout.write(ret_str)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--max_new_tokens", type=int, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--data_type", type=str)
    parser.add_argument("--with_cot", action="store_true")
    parser.add_argument("--sample", type=int, default=-1) # -1 means all
    parser.add_argument("--augment_model", type=str, default=None)  
    parser.add_argument("--num_train_epochs", type=int, required=True)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--inference_method", type=str, required=True, choices=["vanilla", "icl", "prag", "combine"])
    parser.add_argument("--exp_name", type=str, default=None) # extra top-level output dir, e.g. peft-old
    parser.add_argument("--offline_dir", type=str, default="offline") # adapter root, e.g. offline-sweep
    parser.add_argument("--average_adapters", action="store_true") # merge weights 1/n instead of 1
    parser.add_argument("--shuffle_adapters", action="store_true") # load another same-type question's adapters
    parser.add_argument("--shuffle_passages", action="store_true") # icl: use another same-type question's passages
    parser.add_argument("--shuffle_seed", type=int, default=0)
    parser.add_argument("--no_passage_prompt", action="store_true") # vanilla: prompt without "the knowledge provided below"
    parser.add_argument("--data_dir", type=str, default="data_aug") # augmented data root, e.g. data_aug_top20
    parser.add_argument("--num_passages", type=int, default=None) # use only the top-n passages
    parser.add_argument("--rerank", action="store_true") # prag: the top-n passages by cross-encoder score instead of BM25
    # RQ2: peft add_weighted_adapter combination_type (plain versions; linear/ties/dare merge A and B separately)
    parser.add_argument("--merge_strategy", type=str, default="cat", choices=["cat", "linear", "ties", "dare_linear"])
    parser.add_argument("--merge_density", type=float, default=0.5) # ties: share kept; dare: 1 - drop rate
    parser.add_argument("--merge_seed", type=int, default=0)
    # weight per adapter: 1 (sum), 1/n (--average_adapters), 1/n^2 (average for linear/dare_linear: they put
    # sqrt(w) on A and B separately, and PRAG adapters share one A init, so w*n^2 x the average update)
    parser.add_argument("--merge_weight", type=str, default=None, choices=["one", "inv_n", "inv_n2", "relevance"])
    parser.add_argument("--relevance_dir", type=str, default="data_relevance_top20") # scores for --merge_weight=relevance
    # LoRA
    parser.add_argument("--lora_rank", type=int)
    parser.add_argument("--lora_alpha", type=int)
    args = parser.parse_args()
    assert args.lora_rank and args.lora_alpha, "No Config for LoRA"
    assert not args.shuffle_adapters or args.inference_method in ["prag", "combine"]
    assert not args.shuffle_passages or args.inference_method == "icl"
    assert not args.rerank or (args.inference_method == "prag" and args.num_passages and not args.shuffle_adapters
                               and args.merge_weight in ["one", "inv_n", "relevance"]), "--rerank: prag, --num_passages, uniform or relevance weights"
    assert args.merge_weight != "relevance" or (args.merge_strategy == "cat" and not args.shuffle_adapters)
    if args.augment_model is None:
        args.augment_model = args.model_name
    if args.merge_weight is None:
        args.merge_weight = "inv_n" if args.average_adapters else "one"
    assert not (args.average_adapters and args.merge_weight != "inv_n"), "--average_adapters means --merge_weight inv_n"
    print(args)
    main(args)