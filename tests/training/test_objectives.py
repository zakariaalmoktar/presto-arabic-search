import pytest

torch = pytest.importorskip("torch")

from presto_search.training.objectives import (  # noqa: E402
    identity_key,
    multi_positive_infonce_loss,
)


def test_identity_key_normalizes_digits_punctuation_and_unit_spacing() -> None:
    assert identity_key("عبوة ٥٠٠ ml!") == identity_key("عبوة 500ml")


def test_multi_positive_loss_is_finite_and_differentiable() -> None:
    queries = torch.tensor([[1.0, 0.0]], requires_grad=True)
    candidates = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    loss = multi_positive_infonce_loss(
        queries,
        candidates,
        candidate_names=["شاحن ايفون", "غطاء هاتف"],
        positive_indices=[[0]],
        known_positive_keys={"شاحن": frozenset({identity_key("شاحن ايفون")})},
        queries=["شاحن"],
        temperature=0.05,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert queries.grad is not None
