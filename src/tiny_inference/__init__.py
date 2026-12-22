"""tiny-inference-runtime: BPE + training + int8 + KV-cache, stdlib only."""
from .tokenizer import BPETokenizer
from .quantize import QuantizedMatrix, quantize_matrix, quantization_error
from .model import KVCache, TinyTransformer, matvec
from .sampling import greedy, softmax, top_k_sample, make_sampler
from .scheduler import BatchScheduler, Request, RequestResult
from .config import load_config, validate_config, DEFAULTS
from .train import (DEFAULT_TRAIN_CONFIG, Adam, PARAM_NAMES, evaluate,
                    forward_all, loss_and_gradients, split_lines,
                    train_model, train_on_corpus)
from .checkpoint import load_checkpoint, quantized_copy, save_checkpoint
from .parity import (greedy_divergence, matrix_parity, model_parity,
                     probe_vectors, vector_parity)

__version__ = "0.2.0"
__all__ = ["BPETokenizer", "QuantizedMatrix", "quantize_matrix",
           "quantization_error", "KVCache", "TinyTransformer", "matvec",
           "greedy", "softmax", "top_k_sample", "make_sampler",
           "BatchScheduler", "Request", "RequestResult", "load_config",
           "validate_config", "DEFAULTS", "Adam", "PARAM_NAMES",
           "evaluate", "forward_all", "loss_and_gradients", "split_lines",
           "train_model", "train_on_corpus",
           "DEFAULT_TRAIN_CONFIG", "load_checkpoint", "quantized_copy",
           "save_checkpoint", "greedy_divergence", "matrix_parity",
           "model_parity", "probe_vectors", "vector_parity",
           "__version__"]
