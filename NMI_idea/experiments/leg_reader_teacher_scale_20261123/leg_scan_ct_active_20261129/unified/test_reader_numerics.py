"""Small numerical regressions for the public reader graph."""
from types import SimpleNamespace

import numpy as np
import torch

from .reader import FRAMES, PROGRAMS, ROLES, SITES, UnifiedReader, _view_overlap, candidate_evidence
from .reader_objective import geometry_loss


def test_geometry_identical_zero_embeddings_have_finite_gradients():
    embedding = torch.zeros((1, SITES, 3, 4), requires_grad=True)
    prediction = SimpleNamespace(
        embedding=embedding,
        visible=torch.ones((1, SITES, 3), dtype=torch.bool),
    )
    address = np.asarray([[0, 0], [0, 1], [1, 0]], dtype=np.int64)
    distance = np.asarray([[0., 12., 24.], [12., 0., 18.], [24., 18., 0.]], dtype=np.float32)
    data = SimpleNamespace(geodesic_samples=[(address, distance)])

    loss = geometry_loss(prediction, data, [0])
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(embedding.grad).all()


def test_candidate_zero_sqrt_has_finite_gradients():
    probabilities = torch.zeros((1, SITES, PROGRAMS * FRAMES, len(ROLES)), requires_grad=True)
    prediction = SimpleNamespace(
        probabilities=probabilities,
        request=torch.ones((1, SITES, 2)),
        hypothesis_probability=torch.zeros(
            (1, SITES, 2, PROGRAMS * FRAMES + 1), requires_grad=True,
        ),
    )

    score, address = candidate_evidence(prediction)
    score.sum().backward()
    assert torch.isfinite(score).all()
    assert (address < 0).all()
    assert torch.isfinite(probabilities.grad).all()
    assert torch.isfinite(prediction.hypothesis_probability.grad).all()


def _view_fixture(beam):
    pose = torch.zeros((1, 1, PROGRAMS, 1, 3))
    axes = torch.zeros((1, 1, PROGRAMS, 1, 3, 3))
    axes[..., 0, :, 1] = torch.tensor([0., 1., 0.])
    axes[..., 0, :, 2] = torch.as_tensor(beam)
    return SimpleNamespace(pose=pose, axes=axes)


def test_view_overlap_distinguishes_circumferential_and_masks_future():
    same = torch.tensor([[1., 0., 0.]]).expand(PROGRAMS, -1).clone()
    circumferential = same.clone()
    circumferential[1] = torch.tensor([2.**-.5, 0., 2.**-.5])
    future_mutated = same.clone()
    future_mutated[2] = torch.tensor([2.**-.5, 0., 2.**-.5])
    order = torch.tensor([[[1, 2, 0, 0, 0]]])
    same_overlap = _view_overlap(_view_fixture(same), order)
    changed_overlap = _view_overlap(_view_fixture(circumferential), order)
    future_overlap = _view_overlap(_view_fixture(future_mutated), order)

    assert same_overlap[0, 0, 1, 0] > changed_overlap[0, 0, 1, 0]
    # Program 2 is a future view and cannot alter program 1's current weight.
    assert torch.equal(same_overlap[0, 0, 1], future_overlap[0, 0, 1])


def test_message_default_keeps_legacy_explicit_depth():
    assert UnifiedReader().config['message_steps'] == SITES - 1
    assert UnifiedReader(message_steps=2).config['message_steps'] == 2
