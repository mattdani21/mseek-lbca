"""LBCA: Lightweight Block-Compressed Attention retrofit for dense LLMs.

See architecture.md (spec of record). Core invariant: causality (spec section 3.3).
"""

from lbca.config import ModelConfig, TrainConfig, EvalConfig
from lbca.lbca_attention import LBCAttention, LBCACache, compress_kv
from lbca.graft import graft_model, setup_lora, set_gate, set_block_size

__all__ = [
    "ModelConfig",
    "TrainConfig",
    "EvalConfig",
    "LBCAttention",
    "LBCACache",
    "compress_kv",
    "graft_model",
    "setup_lora",
    "set_gate",
    "set_block_size",
]
