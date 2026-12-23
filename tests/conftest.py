import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    AutoModelForCausalLM,
    LlamaConfig,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen3Config,
)

from miniserve.config import EngineConfig
from miniserve.engine import Engine
from miniserve.model import Transformer

torch.set_num_threads(2)

TEMPLATE = (
    "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}\n{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def save_tiny_model(path, kind: str):
    """A random model with the real architecture, small enough to run in milliseconds."""
    common = dict(
        vocab_size=259,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=3,
        num_attention_heads=6,
        num_key_value_heads=2,
        max_position_embeddings=512,
        eos_token_id=258,
        bos_token_id=257,
    )
    config = {
        "llama": lambda: LlamaConfig(**common, tie_word_embeddings=False),
        "qwen2": lambda: Qwen2Config(**common, tie_word_embeddings=True),
        # A head size that is not hidden_size / heads, as in the real Qwen3-0.6B.
        "qwen3": lambda: Qwen3Config(**common, head_dim=16, tie_word_embeddings=True),
    }[kind]()
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32).eval()
    model.save_pretrained(path)
    return model


@pytest.fixture(scope="session", params=["llama", "qwen2", "qwen3"])
def pair(request, tmp_path_factory):
    """(Hugging Face model, our model) with identical weights."""
    path = tmp_path_factory.mktemp(request.param)
    reference = save_tiny_model(path, request.param)
    return reference, Transformer.from_dir(path)


@pytest.fixture(scope="session")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("model")
    save_tiny_model(path, "qwen3")
    return Transformer.from_dir(path)


@pytest.fixture
def make_engine(model):
    def make(**overrides) -> Engine:
        settings = dict(block_size=4, num_blocks=256, max_batch=8, prefill_budget=32)
        return Engine(model, EngineConfig(**settings | overrides))

    return make


@pytest.fixture(scope="session")
def tokenizer():
    """One token per byte, so multi-byte characters are always split over several tokens."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {c: i for i, c in enumerate(alphabet)} | {"<unk>": 256, "<bos>": 257, "<eos>": 258}
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    wrapped = PreTrainedTokenizerFast(tokenizer_object=raw, bos_token="<bos>", eos_token="<eos>")
    wrapped.chat_template = TEMPLATE
    return wrapped
