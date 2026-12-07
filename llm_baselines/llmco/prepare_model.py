"""Write a text-only Gemma-4 checkpoint (``Gemma4ForCausalLM``) from the multimodal release.

``AutoModelForCausalLM`` on google/gemma-4-E2B builds the full image/audio
model, and transformers has no key mapping from the multimodal checkpoint to
``Gemma4ForCausalLM``. This copies the language-model weights
(``model.language_model.*`` -> ``model.*``), the text config, the tokenizer and
the generation config; the vision and audio towers are dropped. The LM head is
tied to the embeddings, as in the release.

  python prepare_model.py --src google/gemma-4-E2B --out $LLMCO_DIR/gemma-4-E2B-text
"""

import argparse
import json
import os

from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer

PREFIX = "model.language_model."


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="google/gemma-4-E2B")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    src = a.src if os.path.isdir(a.src) else snapshot_download(a.src, allow_patterns=["*.json", "*.safetensors"])
    os.makedirs(a.out, exist_ok=True)

    tcfg = AutoConfig.from_pretrained(src).text_config
    tcfg.architectures = ["Gemma4ForCausalLM"]
    tcfg.save_pretrained(a.out)
    AutoTokenizer.from_pretrained(src).save_pretrained(a.out)
    with open(os.path.join(src, "generation_config.json")) as f:
        gen = json.load(f)
    with open(os.path.join(a.out, "generation_config.json"), "w") as f:
        json.dump(gen, f, indent=2)

    tensors = {}
    with safe_open(os.path.join(src, "model.safetensors"), "pt") as f:
        for k in f.keys():
            if k.startswith(PREFIX):
                tensors["model." + k[len(PREFIX):]] = f.get_tensor(k)
    save_file(tensors, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    n = sum(t.numel() for t in tensors.values())
    print(f"wrote {len(tensors)} tensors ({n / 1e9:.2f}B parameters) to {a.out}")


if __name__ == "__main__":
    main()
