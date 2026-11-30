import copy

import pytest
import torch

import dp_modified.backbones.orthogonal_causal_transformer as causal_module
from dp_modified.backbones.orthogonal_causal_transformer import (
    OrthogonalCausalTransformerActionBackbone,
)
from dp_modified.backbones.scalar_maps import StepParameterizedRationalQuadraticSplineScalarMap
from dp_modified.core.types import Condition


def _build(
    *,
    dtype: torch.dtype = torch.float64,
    num_orthogonal_heads: int = 2,
    action_dim: int = 2,
    prediction_horizon: int = 2,
    observation_horizon: int = 2,
    global_cond_dim: int = 6,
    d_model: int = 8,
    num_attention_heads: int = 2,
    num_layers: int = 1,
    ffn_dim: int = 16,
    dropout: float = 0.0,
    head_step_scale: float = 1.0,
    dependency_mode: str = "strict_causal",
    share_transformer_decoder: bool = False,
) -> OrthogonalCausalTransformerActionBackbone:
    torch.manual_seed(20260821)
    return OrthogonalCausalTransformerActionBackbone(
        action_dim=action_dim,
        prediction_horizon=prediction_horizon,
        observation_horizon=observation_horizon,
        global_cond_dim=global_cond_dim,
        num_orthogonal_heads=num_orthogonal_heads,
        d_model=d_model,
        num_attention_heads=num_attention_heads,
        num_layers=num_layers,
        ffn_dim=ffn_dim,
        dropout=dropout,
        head_step_scale=head_step_scale,
        dependency_mode=dependency_mode,
        share_transformer_decoder=share_transformer_decoder,
        scalar_map=StepParameterizedRationalQuadraticSplineScalarMap(bins=8, rate_bound=16.0),
    ).to(dtype=dtype)


def _fixture(
    *,
    batch_size: int = 2,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, Condition]:
    torch.manual_seed(20260822)
    trajectory = torch.randn(batch_size, 2, 2, dtype=dtype)
    time = torch.linspace(0.2, 0.8, batch_size, dtype=dtype)
    condition = Condition(global_cond=torch.randn(batch_size, 6, dtype=dtype))
    return trajectory, time, condition


def test_public_shapes_dtype_and_validation() -> None:
    backbone = _build()
    assert isinstance(backbone.scalar_map, StepParameterizedRationalQuadraticSplineScalarMap)
    trajectory, time, condition = _fixture()
    velocity = backbone.velocity(trajectory, time, condition)
    output = backbone.step(trajectory, time, condition, step_size=1.0 / 16.0, log_prob=torch.zeros(2, dtype=trajectory.dtype))
    inverse = backbone.inverse_step(
        output.trajectory,
        time,
        condition,
        step_size=1.0 / 16.0,
        log_prob=output.log_prob,
    )
    assert velocity.shape == trajectory.shape
    assert output.trajectory.shape == trajectory.shape
    assert output.log_prob.shape == (2,)
    assert output.log_det.shape == (2,)
    assert inverse.trajectory.shape == trajectory.shape
    assert velocity.dtype == trajectory.dtype
    assert output.log_prob.dtype == trajectory.dtype
    assert output.trajectory.device == trajectory.device

    with pytest.raises(ValueError, match="prediction horizon"):
        backbone.velocity(torch.randn(2, 3, 2, dtype=trajectory.dtype), time, condition)
    with pytest.raises(ValueError, match="global_cond.*width"):
        backbone.velocity(trajectory, time, Condition(global_cond=torch.zeros(2, 4, dtype=trajectory.dtype)))
    padded_condition = _build(global_cond_dim=5)
    assert padded_condition.condition_width == 6
    with pytest.raises(ValueError, match="dependency_mode must be strict_causal"):
        _build(dependency_mode="leave_one_out")
    with pytest.raises(ValueError, match="dropout"):
        _build(dropout=0.1)
    with pytest.raises(ValueError, match="even"):
        _build(d_model=7)
    with pytest.raises(ValueError, match="divisible by num_attention_heads"):
        _build(num_attention_heads=3)


def test_default_scale_is_checkpoint_key_and_value_compatible() -> None:
    default = _build()
    explicit = _build(head_step_scale=1.0)
    assert default.head_step_scale == 1.0
    assert explicit.head_step_scale == 1.0
    assert set(default.state_dict()) == set(explicit.state_dict())
    for key, value in default.state_dict().items():
        torch.testing.assert_close(value, explicit.state_dict()[key], atol=0.0, rtol=0.0)
    trajectory, time, condition = _fixture()
    default_step = default.step(trajectory, time, condition, step_size=0.25, log_prob=torch.zeros(2, dtype=trajectory.dtype))
    explicit_step = explicit.step(trajectory, time, condition, step_size=0.25, log_prob=torch.zeros(2, dtype=trajectory.dtype))
    assert torch.equal(default.velocity(trajectory, time, condition), explicit.velocity(trajectory, time, condition))
    assert torch.equal(default_step.trajectory, explicit_step.trajectory)
    assert torch.equal(default_step.log_det, explicit_step.log_det)
    assert not any("head_step_scale" in key for key in default.state_dict())


def test_head_step_scale_multiplies_velocity_and_validates_finite_fraction() -> None:
    unscaled = _build(head_step_scale=1.0)
    scaled = _build(head_step_scale=4.0)
    trajectory, time, condition = _fixture()
    torch.testing.assert_close(
        scaled.velocity(trajectory, time, condition),
        4.0 * unscaled.velocity(trajectory, time, condition),
        atol=1.0e-12,
        rtol=1.0e-12,
    )
    with pytest.raises(ValueError, match=r"head_step_scale=4.0.*step_size=0.5.*\[0,1\]"):
        scaled.step(trajectory, time, condition, step_size=0.5, log_prob=torch.zeros(2, dtype=trajectory.dtype))


def test_scaled_fraction_zero_and_one_match_identity_and_endpoint() -> None:
    backbone = _build(num_orthogonal_heads=1, head_step_scale=4.0)
    trajectory, time, condition = _fixture()
    zero = backbone.step(trajectory, time, condition, step_size=0.0, log_prob=torch.zeros(2, dtype=trajectory.dtype))
    torch.testing.assert_close(zero.trajectory, trajectory, atol=0.0, rtol=0.0)

    flat = trajectory.reshape(2, 4)
    head = backbone.heads[0]
    matrix, transpose = head.rotation()
    y = flat @ transpose
    endpoint = backbone.scalar_map.apply(
        y,
        head.raw_parameters(y, time, condition.global_cond),
    )
    one = backbone.step(trajectory, time, condition, step_size=0.25, log_prob=torch.zeros(2, dtype=trajectory.dtype))
    torch.testing.assert_close(one.trajectory, (endpoint.values @ matrix).reshape_as(trajectory))


def test_scaled_step_exact_logdet_matches_full_jacobian() -> None:
    backbone = _build(head_step_scale=4.0)
    trajectory, time, condition = _fixture(batch_size=1)
    log_prob = torch.zeros(1, dtype=trajectory.dtype)
    output = backbone.step(trajectory, time, condition, step_size=1.0 / 16.0, log_prob=log_prob)
    flat = trajectory.reshape(-1).detach().requires_grad_(True)

    def map_flat(value: torch.Tensor) -> torch.Tensor:
        return backbone.step(
            value.reshape(1, 2, 2),
            time,
            condition,
            step_size=1.0 / 16.0,
            log_prob=log_prob,
        ).trajectory.reshape(-1)

    jacobian = torch.autograd.functional.jacobian(map_flat, flat)
    sign, log_abs_det = torch.linalg.slogdet(jacobian)
    assert sign > 0.0
    torch.testing.assert_close(log_abs_det, output.log_det[0], atol=1.0e-8, rtol=1.0e-8)


def test_scaled_inverse_round_trip_uses_same_homotopy_fraction() -> None:
    backbone = _build(head_step_scale=4.0)
    trajectory, time, condition = _fixture()
    log_prob = torch.tensor([0.3, -1.2], dtype=trajectory.dtype)
    output = backbone.step(trajectory, time, condition, step_size=1.0 / 16.0, log_prob=log_prob)
    inverse = backbone.inverse_step(
        output.trajectory,
        time,
        condition,
        step_size=1.0 / 16.0,
        log_prob=output.log_prob,
    )
    torch.testing.assert_close(inverse.trajectory, trajectory, atol=1.0e-8, rtol=1.0e-8)
    torch.testing.assert_close(inverse.log_prob, log_prob, atol=1.0e-8, rtol=1.0e-8)
    torch.testing.assert_close(inverse.log_det, -output.log_det, atol=1.0e-8, rtol=1.0e-8)


def test_strict_scalar_causality_and_positive_diagonal() -> None:
    backbone = _build(num_orthogonal_heads=1)
    head = backbone.heads[0]
    y = torch.randn(1, 4, dtype=torch.float64, requires_grad=True)
    time = torch.tensor([0.4], dtype=torch.float64)
    condition = torch.randn(1, 6, dtype=torch.float64)

    def scalar_parameters(value: torch.Tensor) -> torch.Tensor:
        return head.raw_parameters(value, time, condition)[0]

    jacobian = torch.autograd.functional.jacobian(scalar_parameters, y)[:, :, 0, :]
    for output_index in range(4):
        assert torch.all(jacobian[output_index, :, output_index:].abs() <= 1.0e-12)

    raw_parameters = head.raw_parameters(y, time, condition)
    mapped = backbone.scalar_map.apply(y, raw_parameters)
    transform_jacobian = torch.autograd.functional.jacobian(
        lambda value: backbone.scalar_map.apply(
            value,
            head.raw_parameters(value, time, condition),
        ).values.reshape(-1),
        y,
    )[..., 0, :]
    torch.testing.assert_close(torch.exp(mapped.log_derivative[0]), torch.diagonal(transform_jacobian))
    assert torch.all(transform_jacobian.triu(diagonal=1).abs() <= 1.0e-12)
    assert torch.all(torch.diagonal(transform_jacobian) > 0.0)
    assert mapped.values.shape == y.shape


def test_learned_frames_are_special_orthogonal_and_independent() -> None:
    backbone = _build(num_orthogonal_heads=4)
    identity = torch.eye(4, dtype=torch.float64)
    rotations = []
    for head in backbone.heads:
        matrix, transpose = head.rotation()
        rotations.append(matrix)
        torch.testing.assert_close(transpose @ matrix, identity, atol=1.0e-10, rtol=1.0e-10)
        torch.testing.assert_close(torch.linalg.det(matrix), torch.ones((), dtype=torch.float64), atol=1.0e-10, rtol=1.0e-10)
    assert not torch.allclose(rotations[0], rotations[1])

    parameter_ids = [id(parameter) for head in backbone.heads for parameter in head.parameters()]
    assert len(parameter_ids) == len(set(parameter_ids))
    head_one_before = {key: value.detach().clone() for key, value in backbone.heads[1].state_dict().items()}
    with torch.no_grad():
        backbone.heads[0].rotation_parameter[0, 0] += 1.0
    for key, value in backbone.heads[1].state_dict().items():
        torch.testing.assert_close(value, head_one_before[key])


def test_shared_decoder_is_registered_once_and_preserves_independent_head_parameters() -> None:
    """Share only the decoder stack while keeping each invertible head distinct."""

    backbone = _build(num_orthogonal_heads=3, share_transformer_decoder=True)
    assert backbone.share_transformer_decoder is True
    assert backbone.shared_transformer_decoder is not None
    assert all(head.decoder is None for head in backbone.heads)

    parameter_names = dict(backbone.named_parameters())
    assert any(name.startswith("shared_transformer_decoder.layers.") for name in parameter_names)
    assert not any(".decoder.layers." in name for name in parameter_names)
    assert len({id(head.rotation_parameter) for head in backbone.heads}) == 3
    assert len({id(head.scalar_projection.weight) for head in backbone.heads}) == 3
    assert len({id(head.output.weight) for head in backbone.heads}) == 3

    independent = _build(num_orthogonal_heads=3)
    assert sum(parameter.numel() for parameter in backbone.parameters()) < sum(
        parameter.numel() for parameter in independent.parameters()
    )

    trajectory, time, condition = _fixture()
    velocity = backbone.velocity(trajectory, time, condition)
    velocity.square().mean().backward()
    shared_parameters = list(backbone.shared_transformer_decoder.parameters())
    assert shared_parameters
    assert all(parameter.grad is not None for parameter in shared_parameters)

    ema_copy = copy.deepcopy(backbone)
    assert ema_copy.shared_transformer_decoder is not None
    assert ema_copy.shared_transformer_decoder is not backbone.shared_transformer_decoder
    assert all(head.decoder is None for head in ema_copy.heads)
    ema_copy.load_state_dict(backbone.state_dict())

    output = backbone.step(
        trajectory,
        time,
        condition,
        step_size=0.25,
        log_prob=torch.zeros(2, dtype=trajectory.dtype),
    )
    inverse = backbone.inverse_step(
        output.trajectory,
        time,
        condition,
        step_size=0.25,
        log_prob=output.log_prob,
    )
    torch.testing.assert_close(inverse.trajectory, trajectory, atol=1.0e-9, rtol=1.0e-9)

    reloaded = _build(num_orthogonal_heads=3, share_transformer_decoder=True)
    reloaded.load_state_dict(backbone.state_dict())
    torch.testing.assert_close(
        reloaded.velocity(trajectory, time, condition),
        backbone.velocity(trajectory, time, condition),
    )


def test_velocity_is_same_input_sum_without_head_averaging() -> None:
    backbone = _build(num_orthogonal_heads=2)
    trajectory, time, condition = _fixture()
    flat = trajectory.reshape(trajectory.shape[0], 4)
    manual = torch.zeros_like(flat)
    for head in backbone.heads:
        matrix, transpose = head.rotation()
        y = flat @ transpose
        raw_parameters = head.raw_parameters(y, time, condition.global_cond)
        velocity = backbone.scalar_map.generator(y, raw_parameters)
        manual = manual + velocity @ matrix
    torch.testing.assert_close(backbone.velocity(trajectory, time, condition), manual.reshape_as(trajectory))


def test_step_is_sequential_and_uses_intermediate_states() -> None:
    backbone = _build(num_orthogonal_heads=2)
    trajectory, time, condition = _fixture()
    step_size = torch.tensor(0.25, dtype=trajectory.dtype)
    flat = trajectory.reshape(trajectory.shape[0], 4)
    manual_log_det = torch.zeros(trajectory.shape[0], dtype=trajectory.dtype)
    for head in backbone.heads:
        matrix, transpose = head.rotation()
        y = flat @ transpose
        raw_parameters = head.raw_parameters(y, time, condition.global_cond)
        mapped = backbone.scalar_map.forward_step(y, raw_parameters, step_size)
        flat = mapped.values @ matrix
        manual_log_det = manual_log_det + mapped.log_derivative.sum(dim=1)
    output = backbone.step(trajectory, time, condition, step_size=step_size, log_prob=torch.zeros(2, dtype=trajectory.dtype))
    torch.testing.assert_close(output.trajectory, flat.reshape_as(trajectory))
    torch.testing.assert_close(output.log_det, manual_log_det)


@pytest.mark.parametrize("step_size", [0.0, 1.0 / 16.0, 1.0])
def test_inverse_round_trip_and_density_update(step_size: float) -> None:
    backbone = _build(num_orthogonal_heads=2)
    trajectory, time, condition = _fixture()
    log_prob = torch.tensor([0.3, -1.2], dtype=trajectory.dtype)
    output = backbone.step(trajectory, time, condition, step_size=step_size, log_prob=log_prob)
    inverse = backbone.inverse_step(output.trajectory, time, condition, step_size=step_size, log_prob=output.log_prob)
    torch.testing.assert_close(inverse.trajectory, trajectory, atol=1.0e-8, rtol=1.0e-8)
    torch.testing.assert_close(inverse.log_prob, log_prob, atol=1.0e-8, rtol=1.0e-8)
    torch.testing.assert_close(inverse.log_det, -output.log_det, atol=1.0e-8, rtol=1.0e-8)


def test_exact_forward_log_det_matches_full_jacobian() -> None:
    backbone = _build(num_orthogonal_heads=2)
    trajectory, time, condition = _fixture(batch_size=1)
    log_prob = torch.zeros(1, dtype=trajectory.dtype)
    output = backbone.step(trajectory, time, condition, step_size=0.25, log_prob=log_prob)
    flat = trajectory.reshape(-1).detach().requires_grad_(True)

    def map_flat(value: torch.Tensor) -> torch.Tensor:
        return backbone.step(
            value.reshape(1, 2, 2),
            time,
            condition,
            step_size=0.25,
            log_prob=log_prob,
        ).trajectory.reshape(-1)

    jacobian = torch.autograd.functional.jacobian(map_flat, flat)
    sign, log_abs_det = torch.linalg.slogdet(jacobian)
    assert sign > 0.0
    torch.testing.assert_close(log_abs_det, output.log_det[0], atol=1.0e-8, rtol=1.0e-8)


def test_identity_and_first_order_consistency() -> None:
    backbone = _build(num_orthogonal_heads=2)
    trajectory, time, condition = _fixture()
    log_prob = torch.zeros(2, dtype=trajectory.dtype)
    identity = backbone.step(trajectory, time, condition, step_size=0.0, log_prob=log_prob)
    torch.testing.assert_close(identity.trajectory, trajectory, atol=0.0, rtol=0.0)
    velocity = backbone.velocity(trajectory, time, condition)
    first = backbone.step(trajectory, time, condition, step_size=1.0e-4, log_prob=log_prob).trajectory
    second = backbone.step(trajectory, time, condition, step_size=5.0e-5, log_prob=log_prob).trajectory
    first_error = ((first - trajectory) / 1.0e-4 - velocity).abs().max()
    second_error = ((second - trajectory) / 5.0e-5 - velocity).abs().max()
    assert float(second_error) <= float(first_error) + 1.0e-10
    assert second_error <= 1.0e-3


def test_first_backward_reaches_every_head_rotation_and_trunk() -> None:
    backbone = _build(num_orthogonal_heads=2)
    trajectory, time, condition = _fixture()
    weight = torch.randn_like(trajectory)
    loss = (backbone.velocity(trajectory, time, condition) * weight).sum()
    loss.backward()
    for head in backbone.heads:
        for parameter_name in ("rotation_parameter", "scalar_projection.weight", "observation_projection.weight", "output.weight"):
            parameter = dict(head.named_parameters())[parameter_name]
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            assert parameter.grad.norm() > 0.0
        decoder_norm = sum(
            parameter.grad.norm()
            for name, parameter in head.named_parameters()
            if name.startswith("decoder.") and parameter.grad is not None
        )
        assert decoder_norm > 0.0


def test_canonical_parameter_count_is_fixed() -> None:
    backbone = OrthogonalCausalTransformerActionBackbone(
        action_dim=5,
        prediction_horizon=5,
        observation_horizon=1,
        global_cond_dim=46,
        num_orthogonal_heads=4,
        d_model=64,
        num_attention_heads=4,
        num_layers=4,
        ffn_dim=256,
        scalar_map=StepParameterizedRationalQuadraticSplineScalarMap(bins=8, rate_bound=16.0),
    )
    assert sum(parameter.numel() for parameter in backbone.parameters()) == 1_229_352


def test_time_embedding_has_no_parameters_and_uses_expected_width() -> None:
    time = torch.tensor([0.0, 0.5], dtype=torch.float64)
    embedding = causal_module._sinusoidal_time_embedding(time, 8)
    assert embedding.shape == (2, 8)
    torch.testing.assert_close(embedding[0, :4], torch.zeros(4, dtype=torch.float64))
    torch.testing.assert_close(embedding[0, 4:], torch.ones(4, dtype=torch.float64))
