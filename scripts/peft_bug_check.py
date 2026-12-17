#!/usr/bin/env python3
"""Shows the peft 0.13.2 unload() bug in PRAG's inference loop (src/inference.py).

For questions 0 and 1 it loads the three passage adapters, merges them ("cat", w=1) and unloads, as
PRAG does, and prints which adapters are in peft_config and which are actually in a LoRA layer.
No generation; nothing is random.

  .venv-peft-old/bin/python scripts/peft_bug_check.py   # 0.13.2: question 1 has only adapter "0" in the layer
  .venv-peft-new/bin/python scripts/peft_bug_check.py   # 0.21.0: all three adapters in the layer
"""
import os
import sys
import peft
from peft import PeftModel

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from root_dir_path import ROOT_DIR   # noqa: E402
from utils import get_model          # noqa: E402

MODEL = "llama3.2-1b-instruct"
ADAPTERS = os.path.join(ROOT_DIR, "offline", MODEL, "rank=2_alpha=32", "popqa",
                        "lr=0.0003_epoch=2_direct", f"aug_model={MODEL}", "total")
LAYER = "base_model.model.model.layers.0.mlp.down_proj"

print(f"peft {peft.__version__}")
model, _, _ = get_model(MODEL)
for question in [0, 1]:
    names = ["0", "1", "2"]
    for k, name in enumerate(names):
        path = os.path.join(ADAPTERS, f"data_{question}", f"passage_{k}")
        if k == 0:
            model = PeftModel.from_pretrained(model, path, adapter_name=name, is_trainable=False)
        else:
            model.load_adapter(path, adapter_name=name)
    model.add_weighted_adapter(adapters=names, weights=[1] * 3, adapter_name="merge", combination_type="cat")
    layer = dict(model.named_modules())[LAYER]
    print(f"question {question}: peft_config {sorted(model.peft_config)}, "
          f"in layer {sorted(k for k in layer.lora_A if k != 'merge')}")
    model.delete_adapter("merge")
    model = model.unload()
