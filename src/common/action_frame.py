"""Action-frame contract for OAT action tokenizers and its Stage-2 guard.

Frames
------
world
    Actions exactly as stored in the dataset (the original recipe).
eef_chunk_start
    World- or base-frame slices re-expressed in the end-effector frame of the
    first step of each chunk: a_eef = R_t^T a, where R_t (world/base <- eef)
    is decoded from the orientation observation at the chunk start. All steps
    of the chunk, including edge padding, use the same R_t. Body-frame rotation
    slices are already relative to the end effector and stay unchanged.
    Row-vector form: a_eef = a @ R_t; inverse a = a_eef @ R_t^T.

A tokenizer trained on eef_chunk_start actions decodes chunk-start EEF-frame
actions. Stage-2 policies feed world-frame dataset actions and have no
per-chunk conversion, so they refuse any tokenizer whose frame is not world.
"""
import copy
import math

import numpy as np
import torch
from omegaconf import OmegaConf

ACTION_FRAMES = ("world", "eef_chunk_start")
NORMALIZER_SYMMETRIES = ("none", "xy_isotropic", "xyz_isotropic")
ORIENTATION_FORMATS = {"quat_xyzw": 4, "rot6d_rows": 6}
ARM_PREFIX_STEPS = 8
SCHEMA_DEFAULTS = {
    "pos_slice": [0, 3],
    "rot_slice": [3, 6],
    "gripper_index": 6,
    "pos_frame": "world",       # world | base
    "rot_frame": "world",       # world | base | body
    "eef_ori_key": None,        # orientation observation used for R_t
    "eef_ori_format": None,     # quat_xyzw | rot6d_rows
    "eef_ori_frame": "world",   # frame the orientation observation is expressed in
    "pos_unit_m": 1.0,          # metres per action unit (metrics only)
    "rot_unit_rad": 1.0,        # radians per action unit (metrics only)
    "gripper_threshold": 0.0,   # closed when the command exceeds this value
}


def plain(value):
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return copy.deepcopy(value)


def resolve_contract(action_frame="world", action_schema=None, normalizer_symmetry="none"):
    """Validate (frame, schema, symmetry); return them with schema defaults filled in."""
    if action_frame not in ACTION_FRAMES:
        raise ValueError(f"action_frame must be one of {ACTION_FRAMES}, got {action_frame!r}")
    if normalizer_symmetry not in NORMALIZER_SYMMETRIES:
        raise ValueError(f"normalizer_symmetry must be one of {NORMALIZER_SYMMETRIES}, "
                         f"got {normalizer_symmetry!r}")
    schema = plain(action_schema)
    if schema is None:
        if action_frame != "world" or normalizer_symmetry != "none":
            raise ValueError(f"action_frame={action_frame!r} with normalizer_symmetry="
                             f"{normalizer_symmetry!r} needs an action_schema")
        return action_frame, None, normalizer_symmetry
    unknown = sorted(set(schema) - set(SCHEMA_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown action_schema fields: {unknown}")
    schema = {**SCHEMA_DEFAULTS, **schema}
    for name in ("pos", "rot"):
        start, stop = (int(x) for x in schema[f"{name}_slice"])
        if stop - start != 3 or start < 0:
            raise ValueError(f"action_schema.{name}_slice must cover three contiguous dims")
        schema[f"{name}_slice"] = [start, stop]
    if schema["pos_frame"] not in ("world", "base"):
        raise ValueError("action_schema.pos_frame must be world or base")
    if schema["rot_frame"] not in ("world", "base", "body"):
        raise ValueError("action_schema.rot_frame must be world, base or body")
    if schema["eef_ori_frame"] not in ("world", "base"):
        raise ValueError("action_schema.eef_ori_frame must be world or base")
    if action_frame == "eef_chunk_start":
        if not schema["eef_ori_key"] or schema["eef_ori_format"] not in ORIENTATION_FORMATS:
            raise ValueError("action_frame=eef_chunk_start needs action_schema.eef_ori_key and "
                             f"eef_ori_format in {tuple(ORIENTATION_FORMATS)}")
        for name in ("pos", "rot"):
            frame = schema[f"{name}_frame"]
            if frame != "body" and frame != schema["eef_ori_frame"]:
                raise ValueError(
                    f"action_frame=eef_chunk_start needs the {name} actions and the EEF orientation in "
                    f"one frame, but {name}_frame={frame!r} while {schema['eef_ori_key']} is in the "
                    f"{schema['eef_ori_frame']!r} frame. A {frame}-frame EEF orientation would be needed "
                    "(e.g. Sink3 commands the arm in the mobile-base frame); use action_frame=world.")
    return action_frame, schema, normalizer_symmetry


# ---------------------------------------------------------------- orientation
def quat_xyzw_to_matrix(quat):
    q = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if (norm < 1e-8).any():
        raise ValueError("Degenerate EEF quaternion")
    x, y, z, w = np.moveaxis(q / norm, -1, 0)
    matrix = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)
    return matrix.reshape(q.shape[:-1] + (3, 3))


def orientation_to_matrix(value, orientation_format):
    """Rotation matrices (world/base <- eef), float64, for quat_xyzw or rot6d_rows data."""
    if orientation_format == "quat_xyzw":
        return quat_xyzw_to_matrix(value)
    if orientation_format == "rot6d_rows":
        # The release's real-robot decoder: two stored matrix rows, Gram-Schmidt.
        from src.model.action_flow_state_history import matrix_from_rotation_6d
        tensor = torch.as_tensor(np.asarray(value, dtype=np.float64))
        return matrix_from_rotation_6d(tensor, "rows").numpy()
    raise ValueError(f"Unknown orientation format {orientation_format!r}")


# ------------------------------------------------------------------ transforms
def _frame_slices(schema):
    """Slices re-expressed by the chunk-start rotation (body-frame slices are not)."""
    return [slice(*schema[f"{name}_slice"]) for name in ("pos", "rot")
            if schema[f"{name}_frame"] != "body"]


def _apply_rotation(actions, rotation, slices):
    """Row-vector product per slice; actions (..., T, D), rotation (..., 3, 3)."""
    if torch.is_tensor(actions):
        out = actions.clone()
        rotation = torch.as_tensor(rotation, device=actions.device, dtype=torch.float64)
        for part in slices:
            out[..., part] = (actions[..., part].double() @ rotation).to(actions.dtype)
        return out
    out = np.array(actions, copy=True)
    rotation = np.asarray(rotation, dtype=np.float64)
    for part in slices:
        out[..., part] = (np.asarray(actions[..., part], dtype=np.float64) @ rotation).astype(out.dtype)
    return out


def _transpose(rotation):
    return rotation.transpose(-1, -2) if torch.is_tensor(rotation) else np.swapaxes(rotation, -1, -2)


def world_to_chunk_eef(actions, rotation, schema):
    """Stored-frame chunk -> chunk-start EEF frame (a @ R_t)."""
    return _apply_rotation(actions, rotation, _frame_slices(schema))


def chunk_eef_to_world(actions, rotation, schema):
    """Chunk-start EEF frame -> stored frame (a @ R_t^T)."""
    return _apply_rotation(actions, _transpose(rotation), _frame_slices(schema))


def rotate_about_z(actions, angle, schema):
    """Apply R_z(angle) to the position and rotation-vector slices (all frames)."""
    c, s = math.cos(angle), math.sin(angle)
    # Row-vector form of v' = R_z v is v @ R_z^T.
    rz_t = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    slices = [slice(*schema["pos_slice"]), slice(*schema["rot_slice"])]
    return _apply_rotation(actions, rz_t, slices)


# ------------------------------------------------------------------ normalizer
def symmetry_groups(schema, symmetry):
    if symmetry == "none":
        return []
    width = 2 if symmetry == "xy_isotropic" else 3
    return [list(range(schema[key][0], schema[key][0] + width)) for key in ("pos_slice", "rot_slice")]


def fit_action_normalizer(data, schema, symmetry, mode="limits", output_max=1.0, output_min=-1.0,
                          range_eps=1e-4, fit_offset=True, **kwargs):
    """Per-dim fit, then one radial scale and zero offset per rotated group.

    With s = max ||v|| over the training samples of a group (xy or xyz of the
    position and the rotation vector), scale = output_max / s and offset = 0,
    so normalize(G v) = G normalize(v) for every rotation G of that group.
    input_stats keep the per-dimension min/max/mean/std of the fitted data.
    """
    from src.model.common.normalizer import SingleFieldLinearNormalizer
    base = SingleFieldLinearNormalizer.create_fit(
        data, last_n_dims=1, mode=mode, output_max=output_max, output_min=output_min,
        range_eps=range_eps, fit_offset=fit_offset, **kwargs)
    groups = symmetry_groups(schema, symmetry)
    if not groups:
        return base
    if mode != "limits" or output_max != -output_min:
        raise ValueError("Symmetric normalization needs limits mode with a symmetric output range")
    flat = torch.as_tensor(np.asarray(data)).reshape(-1, data.shape[-1]).double()
    params = base.params_dict
    scale = params["scale"].detach().clone()
    offset = params["offset"].detach().clone()
    for index in groups:
        radius = float(torch.linalg.vector_norm(flat[:, index], dim=-1).max())
        scale[index] = 1.0 if radius < range_eps else output_max / radius
        offset[index] = 0.0
    stats = {key: value.detach().clone() for key, value in params["input_stats"].items()}
    result = SingleFieldLinearNormalizer.create_manual(scale=scale, offset=offset, input_stats_dict=stats)
    return result.requires_grad_(False)  # match the per-dim fit: statistics, not weights


# --------------------------------------------------------------------- metrics
def _exp_so3(rotvec):
    angle = torch.linalg.vector_norm(rotvec, dim=-1, keepdim=True)
    axis = rotvec / angle.clamp_min(1e-12)
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    k = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(rotvec.shape[:-1] + (3, 3))
    eye = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device).expand_as(k)
    sin, cos = torch.sin(angle)[..., None], torch.cos(angle)[..., None]
    return eye + sin * k + (1 - cos) * (k @ k)


def _compose(rotvecs, body):
    """Compose per-step rotations (B, k, 3): left-multiplied unless body-frame."""
    result = torch.eye(3, dtype=rotvecs.dtype, device=rotvecs.device).expand(rotvecs.shape[0], 3, 3)
    steps = _exp_so3(rotvecs)
    for i in range(rotvecs.shape[1]):
        result = result @ steps[:, i] if body else steps[:, i] @ result
    return result


def _angle(rotation):
    trace = rotation.diagonal(dim1=-2, dim2=-1).sum(-1)
    vee = torch.stack([rotation[..., 2, 1] - rotation[..., 1, 2],
                       rotation[..., 0, 2] - rotation[..., 2, 0],
                       rotation[..., 1, 0] - rotation[..., 0, 1]], dim=-1)
    return torch.atan2(0.5 * torch.linalg.vector_norm(vee, dim=-1), 0.5 * (trace - 1))


@torch.no_grad()
def prefix_metrics(pred, true, schema, prefixes=(4, 8)):
    """Per-sample raw-unit reconstruction metrics on the executed chunk prefix.

    All metrics are invariant to the world <-> chunk-start-EEF change of frame
    (a rotation), so world and EEF tokenizers can be compared directly.
    """
    pred, true = pred.double(), true.double()
    p0, p1 = schema["pos_slice"]
    r0, r1 = schema["rot_slice"]
    arm = [*range(p0, p1), *range(r0, r1)]
    n = ARM_PREFIX_STEPS
    out = {"arm_prefix_mse": ((pred[:, :n, arm] - true[:, :n, arm]) ** 2).mean((1, 2))}
    body = schema["rot_frame"] == "body"
    for k in prefixes:
        pos_err = pred[:, :k, p0:p1] - true[:, :k, p0:p1]
        out[f"pos_mse_p{k}"] = (pos_err ** 2).mean((1, 2))
        out[f"rot_mse_p{k}"] = ((pred[:, :k, r0:r1] - true[:, :k, r0:r1]) ** 2).mean((1, 2))
        out[f"cum_pos_err_mm_p{k}"] = (torch.linalg.vector_norm(pos_err.sum(1), dim=-1)
                                       * schema["pos_unit_m"] * 1000.0)
        unit = schema["rot_unit_rad"]
        rot_pred = _compose(pred[:, :k, r0:r1] * unit, body)
        rot_true = _compose(true[:, :k, r0:r1] * unit, body)
        out[f"cum_rot_err_deg_p{k}"] = torch.rad2deg(_angle(rot_pred.transpose(-1, -2) @ rot_true))
    grip = schema["gripper_index"]
    if grip is not None:
        thr = schema["gripper_threshold"]
        out[f"gripper_agree_p{n}"] = ((pred[:, :n, grip] > thr) == (true[:, :n, grip] > thr)).double().mean(1)
    return out


# ----------------------------------------------------------------- Stage 2
def require_action_frame(tokenizer_or_frame, expected="world", where="Stage 2"):
    """Fail loudly when a tokenizer's action frame differs from what the consumer feeds."""
    if isinstance(tokenizer_or_frame, str):
        frame = tokenizer_or_frame
    else:
        frame = getattr(tokenizer_or_frame, "action_frame", None) or "world"
    if expected is not None and frame != expected:
        raise ValueError(
            f"{where}: the OAT tokenizer was trained with action_frame={frame!r}, but this consumer "
            f"feeds {expected!r}-frame dataset actions and has no per-chunk frame conversion. "
            "Use a world-frame tokenizer checkpoint.")
    return frame


def checkpoint_action_frame(payload):
    """Action frame recorded in a tokenizer checkpoint; 'world' for older checkpoints."""
    found = {}
    metadata = payload.get("metadata") or {}
    if isinstance(metadata, dict) and metadata.get("action_frame") is not None:
        found["metadata"] = metadata["action_frame"]
    cfg = payload.get("cfg")
    if cfg is not None:
        cfg = cfg if OmegaConf.is_config(cfg) else OmegaConf.create(cfg)
        for key in ("tokenizer.action_frame", "task.tokenizer.action_frame",
                    "task.tokenizer.dataset.action_frame"):
            value = OmegaConf.select(cfg, key, default=None)
            if value is not None:
                found[key] = value
    frames = set(found.values())
    if len(frames) > 1:
        raise ValueError(f"Tokenizer checkpoint records inconsistent action frames: {found}")
    return frames.pop() if frames else "world"
