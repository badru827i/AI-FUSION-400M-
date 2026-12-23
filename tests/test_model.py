import pytest
import torch
import yaml

from src.aifusion.model import AIFusionLM, ModelConfig


def tiny_config(**overrides):
    values = dict(
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        max_seq_len=16,
        dropout=0.0,
        tie_word_embeddings=True,
    )
    values.update(overrides)
    return ModelConfig(**values)


def test_forward_shape_and_finite_loss():
    model = AIFusionLM(tiny_config())
    tokens = torch.randint(0, 64, (2, 8))
    result = model(tokens, labels=tokens)
    assert result["logits"].shape == (2, 8, 64)
    assert result["loss"] is not None
    assert torch.isfinite(result["loss"])


def test_backward_pass():
    model = AIFusionLM(tiny_config())
    tokens = torch.randint(0, 64, (1, 8))
    result = model(tokens, labels=tokens)
    result["loss"].backward()
    assert model.token_embedding.weight.grad is not None


def test_tied_embeddings_share_parameter():
    model = AIFusionLM(tiny_config(tie_word_embeddings=True))
    assert model.lm_head.weight is model.token_embedding.weight


def test_untied_embeddings_are_separate():
    model = AIFusionLM(tiny_config(tie_word_embeddings=False))
    assert model.lm_head.weight is not model.token_embedding.weight


@pytest.mark.parametrize("overrides", [
    {"hidden_size": 30, "num_attention_heads": 4},
    {"num_attention_heads": 4, "num_key_value_heads": 3},
    {"num_layers": 0},
    {"dropout": 1.0},
])
def test_invalid_config_is_rejected(overrides):
    with pytest.raises(ValueError):
        tiny_config(**overrides)


def test_repository_yaml_config_loads_into_model_config():
    with open("configs/model.yaml", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    cfg = ModelConfig(**raw["model"])
    assert cfg.vocab_size == 32000
    assert cfg.tie_word_embeddings is True
