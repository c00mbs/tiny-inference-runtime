"""tiny-inference-runtime: BPE + int8 + KV-cache inference, stdlib only."""
from .tokenizer import BPETokenizer
from .quantize import QuantizedMatrix, quantize_matrix, quantization_error
from .model import KVCache, TinyTransformer, matvec
from .sampling import greedy, softmax, top_k_sample, make_sampler
from .scheduler import BatchScheduler, Request, RequestResult
from .config import load_config, validate_config, DEFAULTS

__version__ = "0.1.0"
__all__ = ["BPETokenizer", "QuantizedMatrix", "quantize_matrix",
           "quantization_error", "KVCache", "TinyTransformer", "matvec",
           "greedy", "softmax", "top_k_sample", "make_sampler",
           "BatchScheduler", "Request", "RequestResult", "load_config",
           "validate_config", "DEFAULTS", "__version__"]
