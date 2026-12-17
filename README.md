# Reproducing Parametric RAG

This repository extends the official Parametric RAG (PRAG) code (original README below) with our reproduction:
the main table with the original and a current peft version, the number of merged adapters (RQ1), merging
strategies (RQ2), and what the adapters encode, with matching vs. shuffled adapters and gold passages (RQ3).

## Running it

- `reproduce.sh` lists every command, in order: data, encoding (`src/encode.py`), inference (`src/inference.py`),
  tables and figures. Environments (uv, `pyproject.toml`): `.venv-peft-old` (group `peft-old`, peft 0.13.2), `.venv-peft-new`
  (`peft-new`, peft 0.21.0; on H100s from `requirements-h100.txt`) and `.venv-analysis` (`analysis`).
- `scripts/make_tables.py [main rq1 rq2 rq3 format variance sweep]` writes `tables/` and `figures/`.
- Data: `data_aug.tar.gz` (PRAG's augmented top-3 passages) and `data_aug_top20.tar.gz` (top-20 passages, RQ1);
  extract both in the repository root. `src/score_passages.py` (cross-encoder scores, RQ1),
  `scripts/make_gold_data.py` (gold passages, RQ3), `scripts/make_variance_data.py` (new augmentation per seed),
  `scripts/peft_bug_check.py` (below).
- Options added to `src/inference.py`: `--num_passages`, `--rerank` (cross-encoder order), `--merge_strategy`,
  `--merge_weight` (`one`, `inv_n`, `inv_n2`, `relevance`), `--merge_density`, `--shuffle_adapters`/`--shuffle_passages`
  /`--shuffle_seed` (another question of the same type), `--no_passage_prompt` (vanilla prompt without passages),
  `--data_dir`/`--offline_dir`. `src/encode.py`: `--save_epochs`, `--init_seed`.

## Predictions and significance tests

`output.tar.gz` holds the predictions of all runs in the paper. Every run writes `output/<run>/<model>/rank=<r>_alpha=<a>/<dataset>/lr=..._epoch=<e>_<cot|direct>/aug_model=<model>/<method>/<split>/`
with `predict.json` (prediction and F1 per question), `result.txt` and `config.json` (all arguments and the peft
version). `make_tables.py` reads these files (`scripts/results.py`), so every number and significance test in the
paper can be checked without retraining: paired t-tests over questions, p < 0.05 (RQ2 Bonferroni-corrected).

Gold passages (RQ3) exist for these questions:

| Dataset | Questions | Per type |
|---|---|---|
| 2WQA | 237 (exactly two gold passages) | compositional 133, comparison 67, inference 37 |
| HQA | 300 | bridge 248, comparison 52 |
| PopQA | 177 (top-1 passage contains the answer) | |

## The peft 0.13.2 bug

PRAG loads the passage adapters of a question, merges them with `add_weighted_adapter` and calls `model.unload()`
before the next question (`src/inference.py`). In peft 0.13.2, `unload()` removes the LoRA layers but leaves the
adapter entries in `model.peft_config` (reported in [huggingface/peft#3025](https://github.com/huggingface/peft/issues/3025),
fixed in [#3067](https://github.com/huggingface/peft/pull/3067)). From the second question on, adapters "1" and "2"
are still listed in the config and are not added to the layers again, so the merged adapter contains passage 0 only.
The first question of each run uses all three. With peft 0.21.0 all adapters are applied.

`scripts/peft_bug_check.py` shows this for questions 0 and 1 (adapters in `peft_config` vs. adapters in a LoRA layer):
run it once with `.venv-peft-old` and once with `.venv-peft-new`:

```
peft 0.13.2
question 0: peft_config ['0', '1', '2', 'merge'], in layer ['0', '1', '2']
question 1: peft_config ['0', '1', '2', 'merge'], in layer ['0']
peft 0.21.0
question 0: peft_config ['0', '1', '2', 'merge'], in layer ['0', '1', '2']
question 1: peft_config ['0', '1', '2', 'merge'], in layer ['0', '1', '2']
```

## Answer format (RQ3)

Words in the full output (W) and % of outputs containing "the answer is" (M) per row of the RQ3 table (PopQA is
prefilled with it). `make_tables.py format`.

| Model | Passages | Method | 2WQA W | 2WQA M | HQA W | HQA M | PopQA W |
|---|---|---|---|---|---|---|---|
| llama3.2-1b-instruct |  | Vanilla | 74.2 | 95 | 76.8 | 81 | 8.6 |
|  | Original | RAG | 68.3 | 90 | 60.2 | 61 | 7.8 |
|  |  | PRAG | 47.6 | 100 | 60.4 | 98 | 4.8 |
|  |  | PRAG shuffled | 47.4 | 99 | 59.9 | 99 | 2.4 |
|  | Gold | RAG | 68.3 | 92 | 60.9 | 71 | 7.8 |
|  |  | PRAG 1 ep. | 50.2 | 100 | 60.0 | 99 | 4.9 |
|  |  | PRAG shuffled 1 ep. | 49.1 | 100 | 59.7 | 99 | 4.7 |
|  |  | PRAG 8 ep. | 39.9 | 99 | 51.4 | 98 | 9.9 |
|  |  | PRAG shuffled 8 ep. | 40.5 | 99 | 48.5 | 98 | 5.6 |
| qwen2.5-1.5b-instruct |  | Vanilla | 28.2 | 76 | 32.8 | 54 | 12.2 |
|  | Original | RAG | 31.9 | 35 | 37.3 | 24 | 10.0 |
|  |  | PRAG | 27.6 | 79 | 35.9 | 83 | 3.8 |
|  |  | PRAG shuffled | 29.4 | 78 | 35.7 | 86 | 3.3 |
|  | Gold | RAG | 29.8 | 32 | 31.1 | 17 | 10.0 |
|  |  | PRAG 1 ep. | 32.5 | 78 | 43.8 | 76 | 5.7 |
|  |  | PRAG shuffled 1 ep. | 31.1 | 79 | 44.0 | 76 | 5.1 |
|  |  | PRAG 8 ep. | 27.2 | 82 | 33.0 | 90 | 6.5 |
|  |  | PRAG shuffled 8 ep. | 28.7 | 79 | 34.0 | 90 | 4.4 |
| llama3-8b-instruct |  | Vanilla | 29.3 | 91 | 27.7 | 44 | 4.7 |
|  | Original | RAG | 36.0 | 68 | 34.6 | 43 | 7.9 |
|  |  | PRAG | 32.6 | 99 | 38.0 | 96 | 11.3 |
|  |  | PRAG shuffled | 32.0 | 100 | 36.5 | 98 | 6.8 |
|  | Gold | RAG | 33.4 | 74 | 35.0 | 54 | 7.9 |
|  |  | PRAG 1 ep. | 31.6 | 100 | 36.1 | 99 | 8.6 |
|  |  | PRAG shuffled 1 ep. | 31.7 | 100 | 36.2 | 99 | 5.0 |
|  |  | PRAG 8 ep. | 32.2 | 100 | 37.2 | 99 | 11.3 |
|  |  | PRAG shuffled 8 ep. | 32.1 | 98 | 38.2 | 99 | 9.1 |

## LoRA rank and epochs

F1 of PRAG (Avg, retrieved BM25 top-3 passages, not the gold passages) on PopQA with LLaMA-1B for different LoRA
ranks and training epochs, with $\alpha = 32\sqrt{r/2}$. The original setting is rank 2 with two epochs on PopQA.
Size is the size of one adapter. Not in the paper; `make_tables.py sweep`.

| Rank (α) | Size | 1 ep. | 2 ep. | 3 ep. | 4 ep. | 8 ep. |
|---|---|---|---|---|---|---|
| 2 (32) | 3.9 MB | 14.36 | 21.25 | 24.74 | 25.38 | **29.85** |
| 4 (45) | 7.9 MB | 19.56 | 24.58 | 28.23 | 29.52 | 29.24 |
| 8 (64) | 15.7 MB | 21.03 | 25.91 | 29.05 | 28.46 | 28.51 |
| 16 (91) | 31.5 MB | 21.71 | 29.29 | 26.22 | 27.27 | 26.87 |

---

# Parametric RAG

📢 **News: this work has been accepted at the SIGIR 2025!**




![Overall Analysis](assets/overall.png)

![Overall Analysis](assets/ParametricRAG.gif)


## Overview

**Welcome to the Official Repository of Parametric Retrieval-Augmented Generation (Parametric RAG)!**

This repository contains the code, datasets models used in our paper:
 **"Parametric Retrieval-Augmented Generation"**.



**If you find our project interesting or helpful, we would sincerely appreciate it if you could give us a star! Your support is a tremendous encouragement to us!**



#### What is Parametric RAG?

Parametric RAG introduces a new paradigm for retrieval-augmented generation by embedding external knowledge directly into the parametric space of Large Language Models (LLMs). This approach overcomes the limitations of traditional in-context RAG methods by:

- Reducing computational overhead by avoiding large context windows.

- Deeply integrating external knowledge into the Feed-Forward Networks (FFN) of LLMs for improved reasoning and synthesis.



#### What’s Included?

- End-to-end implementation of the Parametric RAG pipeline.
- Preprocessed benchmark datasets for experiments and scripts for customizing and adding new datasets.

## Reproduce Paper Results

In the following GitHub repository, we demonstrate how to test the performance of Parametric RAG on various QA datasets. Specifically, follow these steps to run Parametric RAG:

- **Run the Data Augmentation Module**: This step corresponds to Section 3.2.1 *Self-Augmentation* in the original paper, where documents are transformed into a data-augmented dataset.
- **Generate Parametric Representations of Documents**: This step corresponds to Section 3.2.2 *Additional Parameter Training* in the original paper, where additional LoRA parameters are trained.
- **Inference**: Merge the parametric representations of relevant documents, insert them into the LLM, and use the updated LLM for inference.

All the prompts used in the experiment are displayed in the `all_prompt.md` file.

### Install Environment

```
conda create -n prag python=3.10.4
conda activate prag
pip install torch==2.1.0
pip install -r requirements.txt
```

Please change the `ROOT_DIR` variable in `src/root_dir_path.py` to the folder address where you store PRAG.

### Self-Augmentation

You can directly use the pre-augmented data file `data_aug.tar.gz`. To extract it, run the command `tar -xzvf data_aug.tar.gz` in your terminal.

If you want to perform data augmentation yourself, please process it as follows.

#### Prepare BM25 for retrieval

1. Download the Wikipedia dump from the [DPR repository](https://github.com/facebookresearch/DPR/blob/main/dpr/data/download_data.py#L32) using the following command

```bash
mkdir -p data/dpr
wget -O data/dpr/psgs_w100.tsv.gz https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz
pushd data/dpr
gzip -d psgs_w100.tsv.gz
popd
```

2. Use Elasticsearch to index the Wikipedia dump

```bash
cd data
wget -O elasticsearch-8.15.0.tar.gz https://artifacts.elastic.co/downloads/elasticsearch/elasticsearch-8.15.0-linux-x86_64.tar.gz  # download Elasticsearch
tar zxvf elasticsearch-8.15.0.tar.gz
rm elasticsearch-8.15.0.tar.gz 
cd elasticsearch-8.15.0
nohup bin/elasticsearch &  # run Elasticsearch in background
cd ../..
python prep_elastic.py --data_path data/dpr/psgs_w100.tsv --index_name wiki  # build index
```

#### Download dataset

For 2WikiMultihopQA:

Download the [2WikiMultihopQA](https://www.dropbox.com/s/ms2m13252h6xubs/data_ids_april7.zip?e=1) dataset from its repository <https://www.dropbox.com/s/ms2m13252h6xubs/data_ids_april7.zip?e=1>. Unzip it and move the folder to `data/2wikimultihopqa`.

For HotpotQA:

```bash
mkdir -p data/hotpotqa
wget -P data/hotpotqa/ http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json
```

For PopQA:

Download the [PopQA](https://github.com/AlexTMallen/adaptive-retrieval?tab=readme-ov-file#popqa) dataset from its repository <https://github.com/AlexTMallen/adaptive-retrieval/blob/main/data/popQA.tsv>, and put the file `popQA.tsv` into folder `data/popqa`.

```bash
mkdir -p data/popqa
wget -P data/popqa https://github.com/AlexTMallen/adaptive-retrieval/blob/main/data/popQA.tsv
```

For ComplexWebQuestions:

Download the [ComplexWebQuestions](https://www.tau-nlp.sites.tau.ac.il/compwebq) dataset from its repository <https://www.dropbox.com/scl/fo/nqujvpg2gc4y0ozkw3wgr/AOzjVEsdUhv2Fx2pamfJlSw?rlkey=746t7xehfqxf1zr867nxiq8aq&e=1>, and put the file `ComplexWebQuestions_dev.json` into folder `data/complexwebquestions`.

#### Data Augmentation:

```bash
python src/augment.py \
    --model_name llama3.2-1b-instruct \
    --dataset 2wikimultihopqa \
    --data_path data/2wikimultihopqa/ \
    --sample 300  \
    --topk 3
```

| **Parameter** | **Example/Options** |
| ------------------------------ | ---------------------------------------------------- |
| `model_name` | `llama3.2-1b-instruct`, `qwen2.5-1.5b-instruct`, `llama3-8b-instruct` |
| `dataset` | `2wikimultihopqa`, `hotpotqa`, `popqa`, `complexwebquestions` |
| `data_path` | folder to the saved data, such as `data/2wikimultihopqa` |
| `sample` | Number of questions to run |
| `topk` | retrieval number |

The results of data augmentation will be stored in the file `data_aug/{dataset}/{data_type}.json`.

If you want to apply data augmentation to a new dataset, the default data format for the augmented data is JSON. Each element in the array should include both a 'question' and an 'answer,' as shown in the example below.

```json
[
    {
        "question": "string",
        "answer": "string or list[string]",
    }
]
```

At this point, the input parameter `dataset` refers to the name of the dataset you’ve set, and `data_path` is the path to the JSON file mentioned above. The last filename in `data_path` will be treated as the `data_type`. The output file will be saved in `data_aug/{your_dataset_name}/{data_type}.json`.





### Document Parameterizing


![Methodology](assets/method.png)

By calling the `src/encode.py` file, you will generate a parameterized representation of the documents (LoRA) for the given dataset. The parameters for this file are as follows:

| **Parameter**                  | **Example/Options**                                  |
| ------------------------------ | ---------------------------------------------------- |
| `model_name`                   | `llama3.2-1b-instruct`, `qwen2.5-1.5b-instruct`, `llama3-8b-instruct` |
| `dataset`                      | `2wikimultihopqa`, `hotpotqa`, `popqa`, `complexwebquestions` |
| `data_type`                    | Not set means using the entire dataset, otherwise, specify a particular data type |
| `with_cot`                     | If included, generate a CoT |
| `sample`                        | Number of questions to run |
| `augment_model`                | Model used for data augmentation. If not set, the current model will be used for augmentation |
| `per_device_train_batch_size`, `num_train_epochs`, `learning_rate` | Training parameters |
| `lora_rank`, `lora_alpha`       | LoRA parameters, dropout will be set to 0 |

When running for the first time with a specific LoRA parameter, an initial random parameter, `base_weight` will be created. All subsequent training will start from this base_weight.

All generated parameters are stored in the `offline` folder. 
The specific location of the parameter files is as follows:

```plain
offline/
├── {model_name}/
│   └── rank={lora_rank}_alpha={lora_alpha}/
│       ├── base_weight/
│       └── {dataset}/
│           └── lr={learning_rate}_epoch={num_train_epochs}/
│               └── aug_model={augment_model}/
│                   └── {data_type}/
│                       └── data_{did}/
│                           └── passage_{pid}/
|                               └── parameters
```

The running parameters of the main experiments in the paper are listed in the `configs` folder.

### Generate

By calling the `src/inference.py` file, you will generate a parameterized representation of the documents (LoRA) for the given dataset. The parameters for this file are as follows:

| **Parameter**                  | **Example/Options**                                  |
| ------------------------------ | ---------------------------------------------------- |
| `model_name`                   | `llama3.2-1b-instruct`, `qwen2.5-1.5b-instruct`, `llama3-8b-instruct` |
| `dataset`                      | `2wikimultihopqa`, `hotpotqa`, `popqa`, `complexwebquestions` |
| `data_type`                    | Not set means using the entire dataset, otherwise, specify a particular data type |
| `with_cot`                     | If included, generate a CoT |
| `sample`                        | Number of questions to run |
| `augment_model`                | Model used for data augmentation. If not set, the current model will be used for augmentation |
| `per_device_train_batch_size`, `num_train_epochs`, `learning_rate` | Training parameters |
| `lora_rank`, `lora_alpha`       | LoRA parameters, dropout will be set to 0 |
| `max_new_tokens` | Number of generate tokens |
| `inference_method` | "icl" is naive RAG, "prag" is our method, and "combine" is using both methods together |

All generated results are stored in the `output` folder. The specific location of the parameter files is as follows:

```plain
offline/
├── {model_name}/
│   └── rank={lora_rank}_alpha={lora_alpha}/
│       └── {dataset}/
│           └── lr={learning_rate}_epoch={num_train_epochs}/
│               └── aug_model={augment_model}/
│                   └── {inference_method}/
│                       └── {data_type}/
│                           ├── config.json
│                           ├── predict.json
│                           └── result.txt
```

Also, the running parameters of the main experiments in the paper are listed in the `configs` folder.

## Warm up LoRA

After calling `python src/get_warmup_data.py`, the initialization training data for finetuning will be generated from the **latter** part of the dataset. The data generation code ensures that there is no data leakage. 

Then, the following code will be used to train and generate two base LoRA weights:


```bash
# the training used 600 data points 
python src/warmup_lora.py \
    --model_name llama3.2-1b-instruct \
    --per_device_train_batch_size 1 \
    --num_train_epochs 1 \
    --learning_rate 3e-4  \
    --block_size 3000 \
    --lora_rank 2 \
    --lora_alpha 32 \
    --with_cot 

# the training used 2000 data points  
python src/warmup_lora.py \
    --model_name llama3.2-1b-instruct \
    --per_device_train_batch_size 1 \
    --num_train_epochs 1 \
    --learning_rate 3e-4  \
    --lora_rank 2 \
    --lora_alpha 32 \
    --block_size 3000  
```
