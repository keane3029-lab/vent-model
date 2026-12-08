---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
model_name: vent-lora
tags:
- base_model:adapter:Qwen/Qwen2.5-0.5B-Instruct
- lora
- sft
- transformers
- trl
licence: license
pipeline_tag: text-generation
---

# Model Card for vent-lora

This model is a fine-tuned version of [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
It has been trained using [TRL](https://github.com/huggingface/trl).

## Quick start

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen2.5-0.5B-Instruct"
adapter_id = "vent-lora"  # path to this folder or its Hub repo id

tokenizer = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
model = PeftModel.from_pretrained(base, adapter_id)
model.eval()

messages = [
    {"role": "system", "content": "you are a calm, supportive listener. reflect what the person said, ask gently what they need, do not give unsolicited advice, never claim to be human."},
    {"role": "user", "content": "my group project partner did nothing again and i had to do all of it"},
]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
with torch.no_grad():
    output_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)
reply = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
print(reply)
```

Use the same system prompt as the training data (`data/vents.jsonl`) for the best match. The adapter alone won't run without the base model.

## Training procedure

 


This model was trained with SFT.

### Framework versions

- PEFT 0.22.0
- TRL: 0.19.1
- Transformers: 5.26.0
- Pytorch: 2.15.0
- Datasets: 5.2.0
- Tokenizers: 0.23.3

## Citations



Cite TRL as:
    
```bibtex
@misc{vonwerra2022trl,
	title        = {{TRL: Transformer Reinforcement Learning}},
	author       = {Leandro von Werra and Younes Belkada and Lewis Tunstall and Edward Beeching and Tristan Thrush and Nathan Lambert and Shengyi Huang and Kashif Rasul and Quentin Gallou{\'e}dec},
	year         = 2020,
	journal      = {GitHub repository},
	publisher    = {GitHub},
	howpublished = {\url{https://github.com/huggingface/trl}}
}
```