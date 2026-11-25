"""Load a cached HF checkpoint in 4-bit (bitsandbytes NF4) one tensor at a time.

Why: on a low-memory Windows machine, memory-mapping a multi-GB safetensors shard can crash
the process (we saw segfaults with safetensors 0.6 and 0.8 on 4 GB shards while 100 MB shards
loaded fine). This loader never maps the file. It reads each tensor with plain file reads,
quantizes linear weights directly onto the GPU and keeps only one tensor in CPU RAM.
No extra disk is used.
"""
import json
import os
import struct

import torch

_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def _local_snapshot(model_id: str) -> str:
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download
    return snapshot_download(model_id, local_files_only=True)


def _iter_tensors(path: str):
    """Yield (name, tensor) from a .safetensors file without mmap."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        for name, info in sorted(((k, v) for k, v in header.items() if k != "__metadata__"),
                                 key=lambda kv: kv[1]["data_offsets"][0]):
            start, end = info["data_offsets"]
            f.seek(base + start)
            buf = bytearray(f.read(end - start))
            yield name, torch.frombuffer(buf, dtype=_DTYPES[info["dtype"]]).reshape(info["shape"])


def load_4bit_lowmem(model_id: str, device: str, compute_dtype=torch.bfloat16, attn_implementation="eager"):
    import bitsandbytes as bnb
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig
    from transformers.integrations.bitsandbytes import replace_with_bnb_linear

    path = _local_snapshot(model_id)
    config = AutoConfig.from_pretrained(path)
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, attn_implementation=attn_implementation, dtype=compute_dtype)
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype)
    model = replace_with_bnb_linear(model, modules_to_not_convert=["lm_head"], quantization_config=qc)

    idx = os.path.join(path, "model.safetensors.index.json")
    shards = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else ["model.safetensors"]
    for shard in shards:
        for name, t in _iter_tensors(os.path.join(path, shard)):
            mod_name, _, pname = name.rpartition(".")
            module = model.get_submodule(mod_name)
            if isinstance(module, bnb.nn.Linear4bit) and pname == "weight":
                module.weight = bnb.nn.Params4bit(t.to(compute_dtype), requires_grad=False,
                                                  quant_type="nf4").to(device)
            else:
                set_module_tensor_to_device(model, name, device, value=t.to(compute_dtype))
            del t
    if getattr(config, "tie_word_embeddings", False):
        model.lm_head.weight = model.get_input_embeddings().weight
    for name, buf in list(model.named_buffers()):
        mod_name, _, bname = name.rpartition(".")
        model.get_submodule(mod_name)._buffers[bname] = buf.to(device)
    leftovers = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if leftovers:
        raise RuntimeError(f"Weights missing from checkpoint: {leftovers[:5]}")
    model.eval()
    return model
