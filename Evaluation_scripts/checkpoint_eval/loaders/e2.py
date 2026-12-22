"""Optional E2 NF4/LoRA loading protocol used by historical precision diagnostics."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path


def install(inference, audit_dir: Path) -> None:
    import torch
    from peft import prepare_model_for_kbit_training

    original = inference.load_model_and_processor

    def load(*args, **kwargs):
        model, processor, adapter = original(*args, **kwargs)
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        count = 0
        for name, param in model.named_parameters():
            if 'lora_A.' in name or 'lora_B.' in name:
                param.data = param.data.to(torch.bfloat16)
                count += 1
        if adapter is not None and count == 0:
            raise RuntimeError('No LoRA tensors found in adapted model')
        model.eval()
        active = []
        if adapter is not None:
            active = getattr(model, 'active_adapters', None)
            active = active() if callable(active) else active
            active = [active] if isinstance(active, str) else active
        inventory = [dict(name=n, shape=list(p.shape), dtype=str(p.dtype),
                          parameter_class=type(p).__name__, requires_grad=p.requires_grad)
                     for n, p in model.named_parameters()]
        audit_dir.mkdir(parents=True, exist_ok=True)
        (audit_dir / 'loading_audit_e2.json').write_text(json.dumps(dict(
            loading_protocol='E2_v1', adapter=str(adapter), active_adapters=active,
            adapter_tensor_count=count, training=model.training,
            autocast_at_load=torch.is_autocast_enabled(), parameters=inventory,
            dtype_tensor_counts=dict(Counter(p['dtype'] for p in inventory)),
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
            indent=2), encoding='utf-8')
        return model, processor, adapter

    inference.load_model_and_processor = load
