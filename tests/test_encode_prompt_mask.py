"""Regression tests for ImageWAM text-conditioning masks."""

import ast
from pathlib import Path
from typing import Sequence, Union

import torch



def _load_encode_prompt():
    """Compile only the lightweight method so tests need no model extras."""
    source_path = Path(__file__).parents[1] / "src" / "imagewam" / "models" / "backbones" / "imagewam.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    method = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "encode_prompt"
    )
    module = ast.Module(body=[ast.fix_missing_locations(method)], type_ignores=[])
    namespace = {"torch": torch, "Sequence": Sequence, "Union": Union}
    exec(compile(module, str(source_path), "exec"), namespace)
    return namespace["encode_prompt"]


class _Tokenizer:
    def __call__(self, prompts, return_mask, add_special_tokens):
        del return_mask, add_special_tokens
        # Right padding deliberately differs between the two prompts.
        ids = torch.tensor([[11, 12, 13], [21, 22, 0]])
        mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.int64)
        assert len(prompts) == ids.shape[0]
        return ids, mask


class _TextEncoder:
    def __call__(self, ids, mask):
        del mask
        values = ids.to(dtype=torch.float32)
        return values.unsqueeze(-1).expand(-1, -1, 2)


def _make_model():
    class _Model:
        pass

    model = _Model()
    model.tokenizer = _Tokenizer()
    model.text_encoder = _TextEncoder()
    model.device = torch.device("cpu")
    return model


def test_encode_prompt_preserves_padding_mask_and_zeroes_padded_embeddings():
    model = _make_model()
    model.encode_prompt = _load_encode_prompt().__get__(model, type(model))
    context, mask = model.encode_prompt(["short", "padded"])

    assert mask.dtype is torch.bool
    assert mask.tolist() == [[True, True, True], [True, True, False]]
    assert torch.equal(context[1, 2], torch.zeros(2))
    assert torch.equal(context[0, 2], torch.full((2,), 13.0))
