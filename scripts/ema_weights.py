"""Write a checkpoint's EMA (averaged) weights as a plain checkpoint, the form
`worker_weights.pt` has. `load_checkpoint` returns the raw weights of an
`epochNNNN.pt`, which can be far weaker (vct-terminus-selfplay-result.md).

    python scripts/ema_weights.py epoch1100.pt ema-e1100.pt
"""
import sys

import torch

src, dst = sys.argv[1:]
payload = torch.load(src, map_location="cpu", weights_only=False)
payload["model_state_dict"] = payload.pop("ema_model_state_dict")
payload.pop("optimizer_state_dict", None)
torch.save(payload, dst)
