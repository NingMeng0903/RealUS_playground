"""Small numerical regressions for the public reader graph."""
from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import torch

from .capture import DEFAULT_SEVERE_FRACTION, capture_cases
from .reader import FRAMES, PROGRAMS, ROLES, SITES, UnifiedReader, _view_overlap, candidate_evidence, prepare_public
from . import reader_objective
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


def test_no_ipe_zeros_all_material_channels():
    layout = (1, SITES, PROGRAMS, FRAMES)
    echo = np.random.default_rng(739).normal(size=(*layout, 2, 8)).astype(np.float32)
    frames = np.broadcast_to(np.eye(3, dtype=np.float32), (*layout, 3, 3))
    public = dict(echo=echo, valid=np.ones(echo.shape[:-1], bool),
                  response_valid=np.ones((*echo.shape[:-1], 2), bool),
                  pose=np.zeros((*layout, 3), np.float32), axes=frames,
                  neutral_xyz=echo[..., :3], neutral_rotation=frames[:, :, 0, 0],
                  site_center=np.zeros((1, SITES, 3), np.float32),
                  anchor=echo[:, 0, 0, 0, 0, :3], anchor_neutral=echo[:, 0, 0, 0, 0, :3],
                  anchor_valid=np.array([True]), cue_address=np.array([[0, 0, 0, 0]]),
                  cue_role=np.array([0]), query_site=np.array([1]), query_id=np.array([0]))
    known = prepare_public(public, materials=False)
    changed = replace(known, **{name: torch.rand_like(getattr(known, name)) for name in (
        'phase', 'jacobian', 'variance', 'anchor_phase', 'anchor_jacobian',
        'extrapolation_ramp', 'anchor_extrapolation_ramp',
    )}, **{name: ~getattr(known, name) for name in (
        'support', 'anchor_support', 'extrapolated', 'anchor_extrapolated',
    )})
    order = np.zeros((1, SITES, PROGRAMS), dtype=np.int64)
    order[0, :2, 0] = [1, 2]
    model = UnifiedReader(width=16, materials=False).eval()
    with torch.inference_mode():
        base, perturbed = model(known, order), model(changed, order)
    for field in fields(base):
        original = getattr(base, field.name)
        value = getattr(perturbed, field.name)
        assert (torch.equal(original, value) if torch.is_tensor(original) else original == value), field.name


def test_severe_fraction_is_deterministic_and_shared_by_paired_modes():
    geometries = {17: [object(), object()]}
    first = list(capture_cases(geometries, [17], 12, 8301, task='full', severe_fraction=.30))
    second = list(capture_cases(geometries, [17], 12, 8301, task='full', severe_fraction=.30))
    assert [[case.severe for case in modes] for modes in first] == [
        [case.severe for case in modes] for modes in second
    ]
    assert all(len({case.severe for case in modes}) == 1 for modes in first)
    assert sum(modes[0].severe for modes in first) == round(12 * .30)
    assert all(case.severe for modes in capture_cases(
        geometries, [17], 2, 8301, task='full', severe_fraction=1.
    ) for case in modes)
    assert not any(case.severe for modes in capture_cases(
        geometries, [17], 2, 8301, task='full', severe_fraction=0.
    ) for case in modes)
    assert DEFAULT_SEVERE_FRACTION['fit'] == .30
    assert DEFAULT_SEVERE_FRACTION['tune'] == .20


def test_repeat_branch_receives_supervised_gradient_from_training_loss(monkeypatch):
    """The repeat model call must receive real supervised role gradients.

    Pairwise correction and unrelated graph terms are zeroed in this focused
    test. The actual supervised implementation still runs for active, before,
    repeat, and active-review predictions.
    """
    rows = 1
    labels = np.asarray([[[0], [1], [0], [1], [0], [1]]], dtype=np.int64)
    junction = labels == 1
    orders = np.zeros((1, SITES, PROGRAMS), dtype=np.int64)

    class FakeData:
        label = labels
        topology = np.zeros_like(labels)
        present = np.ones((1, SITES, 2), dtype=bool)
        matched_pair = np.ones(1, dtype=bool)
        feedback_partner = np.full(1, -1, dtype=np.int64)
        geodesic_samples = [(np.empty((0, 2), dtype=np.int64), np.empty((0, 0), dtype=np.float32))]
        private = {"near_query_junction": junction}
        order = {
            "before_order": orders.copy(),
            "repeat_order": orders.copy(),
            "active_order": orders.copy(),
            "review_order_repeat": orders.copy(),
            "review_order_active": orders.copy(),
        }

        def prepare(self, materials):
            return self

        def subset(self, ids):
            return self

        def to(self, device):
            return self

    def prediction(logits):
        visible = torch.ones((1, SITES, rows), dtype=torch.bool)
        hypotheses = torch.full((1, SITES, 2, 2), .5)
        return SimpleNamespace(
            role_logits=logits,
            probabilities=logits.softmax(-1),
            visible=visible,
            hypothesis_probability=hypotheses,
            request=torch.ones((1, SITES, 2), dtype=torch.bool),
            observed=torch.ones((1, SITES), dtype=torch.bool),
            task=torch.tensor([False]),
            presence_alpha=torch.ones((1, SITES, 2, 2)),
            junction_probability=torch.full((1, SITES, rows), .5),
        )

    class FakeModel:
        config = {"materials": False}

        def __init__(self):
            self.calls = 0
            self.repeat_logits = None

        def __call__(self, prepared, order, **kwargs):
            call = self.calls
            self.calls += 1
            if call == 2:
                logits = torch.zeros((1, SITES, rows, len(ROLES)))
                for site, role in enumerate(labels[0, :, 0]):
                    logits[0, site, 0, 1 - int(role)] = 5.
                logits.requires_grad_()
                self.repeat_logits = logits
            else:
                logits = torch.zeros((1, SITES, rows, len(ROLES)))
                for site, role in enumerate(labels[0, :, 0]):
                    logits[0, site, 0, int(role)] = 3.
                logits.requires_grad_()
            return prediction(logits)

    def zero_term(prediction, *args, **kwargs):
        return prediction.role_logits.sum() * 0.

    monkeypatch.setattr(reader_objective, "transport_loss", zero_term)
    monkeypatch.setattr(reader_objective, "geometry_loss", zero_term)
    monkeypatch.setattr(reader_objective, "branch_contrast_loss", zero_term)
    monkeypatch.setattr(reader_objective, "cross_case_loss", zero_term)
    monkeypatch.setattr(reader_objective, "paired_loss", zero_term)
    model = FakeModel()
    loss, _ = reader_objective.training_loss(
        model, FakeData(), np.asarray([0]), "cpu", torch.ones(1, dtype=torch.bool),
        (.98, .16, .80, .52, .83),
    )
    loss.backward()
    assert model.calls == 4
    assert torch.isfinite(loss)
    assert model.repeat_logits is not None and model.repeat_logits.grad is not None
    assert torch.isfinite(model.repeat_logits.grad).all()
    sites = torch.arange(SITES)
    true_roles = torch.as_tensor(labels[0, :, 0])
    true_grad = model.repeat_logits.grad[0, sites, 0, true_roles]
    assert torch.all(true_grad < 0), true_grad


def test_geometry_loss_is_scale_invariant():
    rng = torch.Generator().manual_seed(20261129)
    raw = torch.randn((1, SITES, 4, 8), generator=rng)
    embedding = raw / raw.norm(dim=-1, keepdim=True)
    prediction = SimpleNamespace(
        embedding=embedding,
        visible=torch.ones((1, SITES, 4), dtype=torch.bool),
    )
    address = np.asarray([[0, 0], [0, 1], [1, 0], [2, 1], [3, 0]], dtype=np.int64)
    base = np.asarray([
        [0., 10., 45., 140., np.inf],
        [10., 0., 50., 145., np.inf],
        [45., 50., 0., 95., np.inf],
        [140., 145., 95., 0., np.inf],
        [np.inf, np.inf, np.inf, np.inf, 0.],
    ], dtype=np.float32)
    loss_1x = geometry_loss(prediction, SimpleNamespace(geodesic_samples=[(address, base)]), [0])
    loss_scaled = geometry_loss(prediction, SimpleNamespace(geodesic_samples=[(address, base * 3.7)]), [0])
    loss_shrunk = geometry_loss(prediction, SimpleNamespace(geodesic_samples=[(address, base * 0.25)]), [0])
    assert torch.isfinite(loss_1x)
    assert torch.allclose(loss_1x, loss_scaled, atol=1e-5)
    assert torch.allclose(loss_1x, loss_shrunk, atol=1e-5)


def test_branch_contrast_loss_separates_branches():
    raw = torch.randn((1, SITES, 3, 8), requires_grad=True)
    embedding = raw / raw.norm(dim=-1, keepdim=True)
    prediction = SimpleNamespace(
        embedding=embedding,
        visible=torch.ones((1, SITES, 3), dtype=torch.bool),
    )
    topology = torch.tensor([[[0, 0, 1], [0, 1, 2], [0, 2, 2], [0, -1, 1], [0, 0, 2], [0, 1, 2]]])
    loss = reader_objective.branch_contrast_loss(prediction, topology)
    loss.backward()
    assert torch.isfinite(loss) and loss.item() > 0.
    assert raw.grad is not None and torch.isfinite(raw.grad).all() and raw.grad.abs().sum() > 0.
