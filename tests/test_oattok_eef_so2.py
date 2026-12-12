"""Stage-1 OAT tokenizer: EEF chunk-start frame, SO(2)_z augmentation, symmetric
normalizer, external validation, Stage-2 guards and regressions.

Run: /venv/oat/bin/python -m pytest -q tests/test_oattok_eef_so2.py
Uses local datasets and the pre-change golden outputs; tests skip when a local
input is missing. Smoke runs train 2 batches on the device given by
OATTOK_SMOKE_GPU, else by a CUDA_VISIBLE_DEVICES the caller set ('' = CPU),
else on GPU 0 when idle, else on CPU.
"""
import contextlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.common.action_frame import (  # noqa: E402
    checkpoint_action_frame, chunk_eef_to_world, fit_action_normalizer, orientation_to_matrix,
    prefix_metrics, require_action_frame, resolve_contract, rotate_about_z, world_to_chunk_eef)
from src.dataset.zarr_dataset import ZarrDataset  # noqa: E402
from src.dataset.real_robot_dataset import (  # noqa: E402
    RealRobotZarrDataset, RealRobotZarrDatasetWithPrevWindow)
from src.dataset.zarr_dataset_with_prev_window import ZarrDatasetWithPrevWindow  # noqa: E402
from src.tokenizer.oat.augment.so3_action_chunk_aug import (  # noqa: E402
    SO3ActionChunkAug, so3_exp_map, so3_log_map)

ANALYSIS = Path("/workspace/analysis/oattok_eef_so2_plan_review_20261211")
GOLDEN = ANALYSIS / "golden" / "golden.pt"
LIBERO = "/workspace/shared_data/libero/libero10_N500.zarr"
MG = "/workspace/ysk/past2next_bug_fixed/data/mimicgen/"
MG_SMOOTH, MG_SMOOTH_VAL = MG + "mimicgen6_smooth_N50.zarr", MG + "mimicgen6_smooth_val.zarr"
MG_RAW_VAL = MG + "mimicgen6_val.zarr"
PEN = "/workspace/ysk/zarr/.past2next_analysis_293f8b9/pen_cabinet_N67.zarr"
OLD_CKPT = "/workspace/ysk/past2next_bug_fixed/data/pretrained/p2n_vla/oat_from_upd030000.ckpt"
SIM_SCHEMA = OmegaConf.to_container(
    OmegaConf.load(ROOT / "src/config/task/tokenizer/libero/libero10.yaml").action_schema)
REAL_SCHEMA = OmegaConf.to_container(
    OmegaConf.load(ROOT / "src/config/task/tokenizer/real_robot/generic.yaml").action_schema)


def need(*paths):
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        pytest.skip(f"missing local input: {missing}")


@pytest.fixture(scope="session")
def golden():
    need(GOLDEN)
    return torch.load(GOLDEN, weights_only=False)


def random_rotations(n, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    return orientation_to_matrix(q / np.linalg.norm(q, axis=1, keepdims=True), "quat_xyzw"), q


# ------------------------------------------------------------------ frames
def test_frame_roundtrip_quat_rot6d_and_body_slice():
    R, q = random_rotations(64)
    assert np.allclose(R @ np.swapaxes(R, -1, -2), np.eye(3), atol=1e-12)
    rows = np.concatenate([R[:, 0], R[:, 1]], axis=-1)  # two stored matrix rows
    assert np.allclose(orientation_to_matrix(rows, "rot6d_rows"), R, atol=1e-12)
    actions = np.random.default_rng(1).normal(size=(64, 16, 7)).astype(np.float32)
    for schema in (SIM_SCHEMA, REAL_SCHEMA):
        _, schema, _ = resolve_contract("world", schema, "none")
        eef = world_to_chunk_eef(actions, R, schema)
        assert np.allclose(chunk_eef_to_world(eef, R, schema), actions, atol=1e-5)
        # position: a_eef = R^T a
        assert np.allclose(eef[:, :, 0:3], np.einsum("nji,ntj->nti", R, actions[:, :, 0:3]), atol=1e-5)
        assert np.array_equal(eef[:, :, 6], actions[:, :, 6])
    eef = world_to_chunk_eef(actions, R, REAL_SCHEMA)
    assert np.array_equal(eef[:, :, 3:6], actions[:, :, 3:6]), "body-frame rotation must not move"
    torch_eef = world_to_chunk_eef(torch.from_numpy(actions), torch.from_numpy(R), SIM_SCHEMA)
    assert np.allclose(torch_eef.numpy(), world_to_chunk_eef(actions, R, SIM_SCHEMA), atol=1e-5)


def test_rows_decoder_refactor_is_behavior_identical():
    from src.model.action_flow_state_history import matrix_from_rotation_6d

    def original(value, layout):  # the pre-refactor method body
        first, second = value[..., :3], value[..., 3:]
        first = first / torch.linalg.vector_norm(first, dim=-1, keepdim=True)
        second = second - (first * second).sum(dim=-1, keepdim=True) * first
        second = second / torch.linalg.vector_norm(second, dim=-1, keepdim=True)
        third = torch.linalg.cross(first, second, dim=-1)
        return torch.stack((first, second, third), dim=-2 if layout == "rows" else -1)

    value = torch.randn(32, 6, generator=torch.Generator().manual_seed(0))
    for layout in ("rows", "columns"):
        assert torch.equal(matrix_from_rotation_6d(value, layout), original(value, layout))


def test_contract_rejects_mismatched_frames():
    sink = OmegaConf.to_container(
        OmegaConf.load(ROOT / "src/config/task/tokenizer/robocasa/sink3.yaml").action_schema)
    resolve_contract("world", sink, "none")
    with pytest.raises(ValueError, match="base-frame EEF orientation"):
        resolve_contract("eef_chunk_start", sink, "none")
    with pytest.raises(ValueError, match="needs an action_schema"):
        resolve_contract("eef_chunk_start", None, "none")
    with pytest.raises(ValueError):
        resolve_contract("eef", SIM_SCHEMA, "none")


def _median_cos(a, b, keep_quantile=0.5):
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    keep = (na > np.quantile(na, keep_quantile)) & (nb > 1e-9)
    return float(np.median((a[keep] * b[keep]).sum(-1) / (na[keep] * nb[keep])))


@pytest.mark.parametrize("name,path,key,fmt,declared", [
    ("libero", LIBERO, "robot0_eef_quat", "quat_xyzw", "world"),
    ("mimicgen6_smooth", MG_SMOOTH, "robot0_eef_quat", "quat_xyzw", "world"),
    ("pen_cabinet", PEN, "robot0_eef_rot6d", "rot6d_rows", "body"),
])
def test_data_convention_cosine(name, path, key, fmt, declared):
    """Rotation actions vs observed one-step orientation change, through the
    production decoders: the declared convention agrees, wrong ones do not."""
    need(path)
    from scipy.spatial.transform import Rotation
    root = zarr.open(path, "r")
    ends = root["meta/episode_ends"][:]
    starts = np.r_[0, ends[:-1]]
    idx = np.concatenate([np.arange(s, e - 1) for s, e in zip(starts, ends)])
    action, ori = root["data/action"][:][idx], root["data/" + key][:]
    pos = root["data/robot0_eef_pos"][:]

    def increments(R0, R1, frame):
        rel = R1 @ np.swapaxes(R0, -1, -2) if frame == "world" else np.swapaxes(R0, -1, -2) @ R1
        return Rotation.from_matrix(rel).as_rotvec()

    R0, R1 = orientation_to_matrix(ori[idx], fmt), orientation_to_matrix(ori[idx + 1], fmt)
    assert _median_cos(action[:, 3:6], increments(R0, R1, declared)) > 0.85
    assert _median_cos(action[:, 0:3], pos[idx + 1] - pos[idx]) > 0.85
    wrong = {"world": "body", "body": "world"}[declared]
    assert _median_cos(action[:, 3:6], increments(R0, R1, wrong)) < 0.3
    if fmt == "quat_xyzw":  # misreading xyzw storage as wxyz
        W0, W1 = (orientation_to_matrix(np.roll(ori[i], -1, -1), fmt) for i in (idx, idx + 1))
        assert _median_cos(action[:, 3:6], increments(W0, W1, declared)) < 0.3
    else:  # misreading stored rows as columns (= transposed matrices)
        C0, C1 = np.swapaxes(R0, -1, -2), np.swapaxes(R1, -1, -2)
        assert _median_cos(action[:, 3:6], increments(C0, C1, declared)) < 0.3


# -------------------------------------------------------------- normalizer
@pytest.fixture(scope="session")
def mimicgen_eef():
    need(MG_SMOOTH, MG_SMOOTH_VAL)
    return ZarrDataset(zarr_path=MG_SMOOTH, validation_zarr_path=MG_SMOOTH_VAL, obs_keys=[],
                       n_obs_steps=0, n_action_steps=16, val_ratio=0.0,
                       action_frame="eef_chunk_start", action_schema=SIM_SCHEMA,
                       normalizer_symmetry="xy_isotropic")


def test_eef_windows_match_samples_and_padding(mimicgen_eef):
    windows = mimicgen_eef.training_action_windows()
    assert windows.shape == (len(mimicgen_eef), 16, 7)
    for i in (0, 1234, len(mimicgen_eef) - 1):  # the last window is edge-padded
        assert np.allclose(mimicgen_eef[i]["action"].numpy(), windows[i], atol=1e-6)
    assert "robot0_eef_quat" not in mimicgen_eef[0]["obs"]
    assert mimicgen_eef.obs_keys == []


@pytest.mark.parametrize("symmetry", ["xy_isotropic", "xyz_isotropic"])
def test_symmetric_normalizer_equivariance(mimicgen_eef, symmetry):
    from scipy.spatial.transform import Rotation
    windows = mimicgen_eef.training_action_windows()
    norm = fit_action_normalizer(windows, SIM_SCHEMA, symmetry)
    params = norm.params_dict
    assert not any(p.requires_grad for p in norm.parameters())
    assert set(params["input_stats"].keys()) == {"min", "max", "mean", "std"}
    width = 2 if symmetry == "xy_isotropic" else 3
    for start in (0, 3):
        group = slice(start, start + width)
        assert torch.all(params["offset"][group] == 0)
        assert torch.unique(params["scale"][group]).numel() == 1
        radius = np.linalg.norm(windows[..., group].reshape(-1, width), axis=-1).max()
        assert math.isclose(float(params["scale"][start]), 1.0 / radius, rel_tol=1e-6)
    x = torch.from_numpy(windows[:512])
    rotations = (Rotation.from_euler("z", np.linspace(0.3, 6.0, 512)) if width == 2
                 else Rotation.random(512, random_state=0)).as_matrix()
    G = torch.from_numpy(rotations).float()

    def act(v):
        out = v.clone()
        for s in (slice(0, 3), slice(3, 6)):
            out[..., s] = torch.einsum("nij,ntj->nti", G, v[..., s])
        return out

    lhs, rhs = norm.normalize(act(x)), act(norm.normalize(x))
    assert torch.allclose(lhs, rhs, atol=1e-5)
    assert float(norm.normalize(x)[..., 0:2].norm(dim=-1).max()) <= 1.0 + 1e-6


def test_normalizer_fit_uses_training_windows_only():
    need(LIBERO)
    ds = ZarrDataset(zarr_path=LIBERO, obs_keys=[], n_obs_steps=0, n_action_steps=16, seed=42,
                     val_ratio=0.1, action_frame="eef_chunk_start", action_schema=SIM_SCHEMA,
                     normalizer_symmetry="xy_isotropic")
    val = ds.get_validation_dataset()
    assert len(val) > 0
    assert torch.equal(ds.get_normalizer()["action"].params_dict["scale"],
                       val.get_normalizer()["action"].params_dict["scale"])
    assert len(ds.training_action_windows()) == len(ds) and len(val.training_action_windows()) == len(ds)
    episodes = np.flatnonzero(~ds.normalization_train_mask)
    ends = np.asarray(ds.replay_buffer.episode_ends)
    held_out_start = 0 if episodes[0] == 0 else ends[episodes[0] - 1]
    assert held_out_start not in set(ds.seq_sampler.indices[:, 0])


# ------------------------------------------------------- external validation
def _copy_lowdim(src, dst):
    root = zarr.open(src, "r")
    out = zarr.open_group(str(dst), "w")
    out.attrs.update(dict(root.attrs))
    out.create_dataset("meta/episode_ends", data=root["meta/episode_ends"][:])
    for key in ("action", "robot0_eef_quat"):
        out.create_dataset(f"data/{key}", data=root[f"data/{key}"][:])
    return str(dst)


def test_external_validation_rules(mimicgen_eef, tmp_path):
    val = mimicgen_eef.get_validation_dataset()
    assert len(val) > 0 and val.action_frame == "eef_chunk_start"
    with pytest.raises(RuntimeError, match="forbidden"):
        val.get_normalizer()
    kwargs = dict(obs_keys=[], n_obs_steps=0, n_action_steps=16)
    with pytest.raises(ValueError, match="val_ratio=0"):
        ZarrDataset(zarr_path=MG_SMOOTH, validation_zarr_path=MG_SMOOTH_VAL, val_ratio=0.1, **kwargs)
    with pytest.raises(ValueError, match="is the training zarr"):
        ZarrDataset(zarr_path=MG_SMOOTH, validation_zarr_path=MG_SMOOTH, **kwargs).get_validation_dataset()
    need(MG_RAW_VAL)
    # smooth training demos include the raw held-out demos: different smoothing, same names
    with pytest.raises(ValueError, match="smoothing"):
        ZarrDataset(zarr_path=MG_SMOOTH, validation_zarr_path=MG_RAW_VAL, **kwargs).get_validation_dataset()
    copy = _copy_lowdim(MG_RAW_VAL, tmp_path / "val_copy.zarr")
    with pytest.raises(ValueError, match="overlap"):
        ZarrDataset(zarr_path=MG_RAW_VAL, validation_zarr_path=copy, **kwargs).get_validation_dataset()
    # no demo names: byte-identical episodes are still refused
    plain = zarr.open_group(copy, "a")
    del plain.attrs["demo_names_by_task"]
    with pytest.raises(ValueError, match="duplicate training episodes"):
        ZarrDataset(zarr_path=MG_RAW_VAL, validation_zarr_path=copy, **kwargs).get_validation_dataset()


# ------------------------------------------------------------ augmentation
def test_so2_z_constraints():
    with pytest.raises(ValueError, match="conjugate"):
        SO3ActionChunkAug(mode="left_noise", augment_position=True, axis_mode="so2_z")
    with pytest.raises(ValueError, match="augment_position"):
        SO3ActionChunkAug(mode="conjugate", augment_position=False, axis_mode="so2_z")
    with pytest.raises(ValueError):
        SO3ActionChunkAug(axis_mode="so2")


def test_so2_z_equals_conjugate_rotation():
    x = torch.randn(256, 16, 7, generator=torch.Generator().manual_seed(3)) * 0.4
    theta = 0.7
    c, s = math.cos(theta), math.sin(theta)
    Q = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    conj = so3_log_map(Q @ so3_exp_map(x[..., 3:6]) @ Q.T)
    linear = rotate_about_z(x, theta, SIM_SCHEMA)
    assert torch.allclose(linear[..., 3:6], conj, atol=2e-5)
    assert torch.allclose(linear[..., 0:3], x[..., 0:3] @ Q.T, atol=1e-6)

    aug = SO3ActionChunkAug(p=1.0, max_angle_deg=45.0, mode="conjugate", augment_position=True,
                            axis_mode="so2_z").train()
    for dtype in (torch.float32, torch.bfloat16):
        y = aug(x.to(dtype)).float()
        xd = x.to(dtype).float()
        assert torch.equal(y[..., 6], xd[..., 6]) and torch.allclose(y[..., 2], xd[..., 2], atol=1e-2)
        assert torch.allclose(y[..., 0:2].norm(dim=-1), xd[..., 0:2].norm(dim=-1), atol=2e-2)
        cosang = (y[..., 0:2] * xd[..., 0:2]).sum(-1) / (y[..., 0:2].norm(dim=-1) * xd[..., 0:2].norm(dim=-1))
        assert float(cosang.clamp(-1, 1).acos().max()) <= math.radians(45.0) + 2e-2
    aug.p = 0.5
    torch.manual_seed(0)
    y = aug(x)
    untouched = (y == x).all(dim=(1, 2))
    assert 0 < int(untouched.sum()) < x.shape[0]  # per-chunk Bernoulli(p) mask


def test_so3_augmentation_bit_identical(golden):
    for mode, pos in [("conjugate", True), ("left_noise", False), ("right_noise", False)]:
        aug = SO3ActionChunkAug(p=0.6, max_angle_deg=30.0, mode=mode, augment_position=pos).train()
        torch.manual_seed(11)
        assert torch.equal(aug(golden["aug_input"].clone()), golden[f"aug_{mode}"]), mode
        assert torch.equal(torch.rand(3), golden[f"aug_{mode}_rng_after"]), mode


# -------------------------------------------------------------- metrics
def test_prefix_metrics_are_frame_invariant():
    x = torch.randn(64, 16, 7, generator=torch.Generator().manual_seed(5)) * 0.5
    y = x + 0.05 * torch.randn(64, 16, 7, generator=torch.Generator().manual_seed(6))
    R, _ = random_rotations(64, seed=2)
    xe, ye = (world_to_chunk_eef(v, torch.from_numpy(R).float(), SIM_SCHEMA) for v in (x, y))
    _, schema, _ = resolve_contract("world", SIM_SCHEMA, "none")
    a, b = prefix_metrics(y, x, schema), prefix_metrics(ye, xe, schema)
    assert set(a) >= {"arm_prefix_mse", "pos_mse_p4", "rot_mse_p8", "cum_pos_err_mm_p8",
                      "cum_rot_err_deg_p4", "gripper_agree_p8"}
    for key in a:
        assert torch.allclose(a[key], b[key], rtol=1e-4, atol=1e-6), key
    zero = prefix_metrics(x, x, schema)
    assert float(zero["cum_rot_err_deg_p8"].max()) < 1e-4 and float(zero["gripper_agree_p8"].min()) == 1.0


# ---------------------------------------------------------- regressions
def test_released_checkpoint_bit_identical(golden):
    """(1) oat_from_upd030000.ckpt: instantiate + strict EMA load, same outputs."""
    need(OLD_CKPT)
    import dill
    import hydra
    from src.common.checkpoint_compat import load_checkpoint
    from src.common.hydra_util import register_new_resolvers
    register_new_resolvers()
    with open(OLD_CKPT, "rb") as stream:
        payload = load_checkpoint(stream, pickle_module=dill, map_location="cpu")
    assert checkpoint_action_frame(payload) == "world"
    tok = hydra.utils.instantiate(payload["cfg"].tokenizer)
    tok.load_state_dict(payload["state_dicts"]["ema_model"], strict=True)
    tok.eval()
    assert tok.action_frame == "world" and tok.action_aug.mode == "left_noise"
    with torch.no_grad():
        assert torch.equal(tok.autoencode(golden["ckpt_input"]), golden["ckpt_autoencode"])
        assert torch.equal(tok.tokenize(golden["ckpt_input"]), golden["ckpt_tokens"])
    require_action_frame(tok, "world")


def test_default_yaml_recipe_unchanged(golden):
    need(LIBERO)
    import hashlib
    import hydra
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(ROOT / "src/config"), version_base=None):
        cfg = compose(config_name="train_oattok_so3aug",
                      overrides=[f"task.tokenizer.dataset.zarr_path={LIBERO}"])
    assert cfg.tokenizer.action_aug.axis_mode == "so3" and cfg.tokenizer.action_frame == "world"
    ds = hydra.utils.instantiate(cfg.task.tokenizer.dataset)
    torch.manual_seed(0)
    model = hydra.utils.instantiate(cfg.tokenizer)
    model.set_normalizer(ds.get_normalizer())
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    assert digest.hexdigest() == golden["yaml_init_sha"]
    idx = np.linspace(0, len(ds) - 1, 256).astype(int)[:64]
    batch = {"action": torch.stack([ds[int(i)]["action"] for i in idx])}
    model.train()
    torch.manual_seed(1)
    assert torch.equal(model(batch).detach(), golden["yaml_train_loss"])


def _same_dataset(ds, ref, items):
    assert np.array_equal(ds.train_mask, ref["train_mask"])
    assert len(ds) == ref["n"] and len(ds.get_validation_dataset()) == ref["n_val"]
    state = ds.get_normalizer().state_dict()
    assert state.keys() == ref["norm"].keys()
    for key, value in ref["norm"].items():
        assert torch.equal(state[key], value), key
    for i, expected in zip(items, ref["items"]):
        item = ds[i]
        flat = {f"{k}/{kk}": vv for k, v in item.items() if isinstance(v, dict)
                for kk, vv in v.items() if torch.is_tensor(vv)}
        flat.update({k: v for k, v in item.items() if torch.is_tensor(v)})
        assert flat.keys() == expected.keys()
        for key, value in expected.items():
            assert torch.equal(flat[key], value), (i, key)


def test_legacy_tokenizer_datasets_unchanged(golden):
    need(LIBERO, PEN)
    ds = ZarrDataset(zarr_path=LIBERO, obs_keys=[], n_obs_steps=0, n_action_steps=16, seed=42, val_ratio=0.1)
    _same_dataset(ds, golden["tok_libero"], [0, 1000, len(ds) - 1])
    pen = RealRobotZarrDataset(zarr_path=PEN, obs_keys=[], n_obs_steps=0, n_action_steps=16,
                               seed=42, val_ratio=0.1)
    _same_dataset(pen, golden["tok_pen"], [0, 500, len(pen) - 1])


def test_policy_prev_window_datasets_unchanged(golden):
    """(2) Stage-2 datasets keep split, normalizer and samples."""
    need(LIBERO, PEN)
    pw = ZarrDatasetWithPrevWindow(
        past_n=7, n_exec_steps=8, zarr_path=LIBERO,
        obs_keys=["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "task_uid"],
        n_obs_steps=2, n_action_steps=16, seed=42, val_ratio=0.1)
    _same_dataset(pw, golden["pw_libero"], [0, 777, len(pw) - 1])
    rpw = RealRobotZarrDatasetWithPrevWindow(
        past_n=7, n_exec_steps=8, zarr_path=PEN,
        obs_keys=["robot0_eef_pos", "robot0_eef_rot6d", "robot0_gripper_qpos", "task_uid"],
        n_obs_steps=2, n_action_steps=16, seed=42, val_ratio=0.1, max_train_episodes=None,
        history_padding="zero", return_history_validity=True)
    _same_dataset(rpw, golden["pw_pen"], [0, 333, len(rpw) - 1])


STAMP = re.compile(r"\d{8}[._/]\d{6}")


def test_classic_launcher_dry_run_unchanged():
    """(3) train_p2n_ar_classic.sh --task libero --dry-run."""
    golden_yaml = ANALYSIS / "golden" / "dry_classic_libero.yaml"
    need(golden_yaml)
    env = dict(os.environ, TRAIN_PY=sys.executable)
    out = subprocess.run([str(ROOT / "train_p2n_ar_classic.sh"), "--task", "libero", "--dry-run"],
                         cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
    strip = lambda text: [line for line in text.splitlines() if not STAMP.search(line)]
    assert strip(out) == strip(golden_yaml.read_text())


def test_resume_mismatch_rules():
    from hydra import compose, initialize_config_dir
    from src.workspace.train_oattok import resume_mismatches
    with initialize_config_dir(config_dir=str(ROOT / "src/config"), version_base=None):
        new = compose(config_name="train_oattok_so3aug")
        eef = compose(config_name="train_oattok_so3aug",
                      overrides=["task.tokenizer.action_frame=eef_chunk_start"])
    legacy = OmegaConf.create(OmegaConf.to_container(new, resolve=False))
    # Strip the contract keys (interpolating nodes before their targets).
    for key in ("action_frame", "normalizer_symmetry", "action_schema"):
        del legacy.tokenizer[key]
        del legacy.task.tokenizer.dataset[key]
    for key in ("action_frame", "normalizer_symmetry", "action_schema"):
        del legacy.task.tokenizer[key]
    del legacy.task.tokenizer.dataset["validation_zarr_path"]
    del legacy.tokenizer.action_aug["axis_mode"]
    assert resume_mismatches(legacy, new) == []
    found = resume_mismatches(new, eef)
    assert any("action_frame" in line for line in found)


# ------------------------------------------------------------ smoke runs
SMOKE = ["training.num_epochs=1", "training.max_train_steps=2", "training.max_val_steps=2",
         "training.checkpoint_every=1", "training.val_every=1", "training.sample_every=1",
         "logging.mode=disabled", "dataloader.batch_size=32", "val_dataloader.batch_size=32",
         "dataloader.num_workers=0", "val_dataloader.num_workers=0",
         "dataloader.persistent_workers=false", "val_dataloader.persistent_workers=false"]
RUNS = {
    "mimicgen_eef_so2": ["task/tokenizer=mimicgen/mimicgen6_smooth", "training.num_demo=300",
                         "task.tokenizer.action_frame=eef_chunk_start",
                         "task.tokenizer.normalizer_symmetry=xy_isotropic",
                         "tokenizer.action_aug.axis_mode=so2_z", "tokenizer.action_aug.max_angle_deg=45.0"],
    "mimicgen_world": ["task/tokenizer=mimicgen/mimicgen6_smooth", "training.num_demo=300",
                       "tokenizer.action_aug=null"],
    "pen_rot6d_eef": ["task/tokenizer=real_robot/generic", "+real_robot_task=pen_cabinet",
                      f"task.tokenizer.dataset.zarr_path={PEN}", "training.num_demo=67",
                      "task.tokenizer.action_frame=eef_chunk_start", "tokenizer.action_aug=null"],
}


def _smoke_device():
    for name in ("OATTOK_SMOKE_GPU", "CUDA_VISIBLE_DEVICES"):  # an explicit choice wins; '' = CPU
        if name in os.environ:
            return os.environ[name]
    try:
        rows = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True).stdout.splitlines()
        used = {r.split(",")[0].strip(): int(r.split(",")[1]) for r in rows}
        return "0" if used.get("0", 10**9) < 1024 else ""
    except (OSError, subprocess.CalledProcessError):
        return ""


def _train(run_dir, overrides, check=True):
    # PCI_BUS_ID keeps the CUDA index equal to the nvidia-smi index checked above.
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=_smoke_device(),
               WANDB_SILENT="true")
    keys = {item.split("=", 1)[0] for item in overrides}  # explicit overrides replace SMOKE values
    smoke = [item for item in SMOKE if item.split("=", 1)[0] not in keys]
    command = [sys.executable, str(ROOT / "scripts/run_workspace.py"), "--config-name=train_oattok_so3aug",
               *overrides, *smoke, "hydra.run.dir=" + json.dumps(str(run_dir))]
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    if check and result.returncode != 0:
        raise AssertionError(f"smoke run failed:\n{result.stdout[-3000:]}\n{result.stderr[-6000:]}")
    return result


@pytest.fixture(scope="session")
def smoke_runs(tmp_path_factory):
    need(MG_SMOOTH, MG_SMOOTH_VAL, PEN)
    base = tmp_path_factory.mktemp("oattok_smoke")
    for name, overrides in RUNS.items():
        _train(base / name, overrides)
    return base


@pytest.mark.parametrize("name", list(RUNS))
def test_smoke_train_reload_and_metadata(smoke_runs, name):
    """(5) 2 training batches, then reload and reproduce the logged metric."""
    from src.tokenizer.oat.tokenizer import OATTok
    import dill
    import hydra
    from src.common.checkpoint_compat import load_checkpoint
    run = smoke_runs / name
    latest = run / "checkpoints" / "latest.ckpt"
    topk = sorted((run / "checkpoints").glob("ep-0000_armmse-*.ckpt"))
    assert latest.is_file() and len(topk) == 1, list((run / "checkpoints").iterdir())
    logs = [json.loads(line) for line in (run / "logs.json").read_text().splitlines()]
    last = logs[-1]
    for key in ("val_arm_prefix_mse", "val_loss", "test_reconst_mse", "val_pos_mse_p4", "val_rot_mse_p8",
                "val_cum_pos_err_mm_p8", "val_cum_rot_err_deg_p8", "val_gripper_agree_p8"):
        assert key in last and math.isfinite(last[key]), key
    frame = "world" if name == "mimicgen_world" else "eef_chunk_start"
    # The SO(2) probe rotates about the chunk-start EEF z axis: EEF-frame runs only.
    if frame == "eef_chunk_start":
        assert "val_reconst_mse_so2_rot" in last and math.isfinite(last["val_reconst_mse_so2_rot"])
    else:
        assert not any("val_reconst_mse_so2_rot" in entry for entry in logs)
    with pytest.raises(ValueError, match="action_frame") if frame != "world" else contextlib.nullcontext():
        OATTok.from_checkpoint(str(latest))
    tok = OATTok.from_checkpoint(str(latest), expected_action_frame=None)
    meta = tok.checkpoint_metadata
    assert tok.action_frame == frame == meta["action_frame"]
    assert meta["normalizer_symmetry"] == tok.normalizer_symmetry
    assert meta["action_schema"] == tok.action_schema
    if name == "mimicgen_eef_so2":
        assert meta["action_aug"]["axis_mode"] == "so2_z" and meta["action_aug"]["max_angle_deg"] == 45.0
        assert "R_z(-phi)" in meta["wrist_camera"]["so2_sign_rule"]
        assert "distribution shift" in meta["wrist_camera"]["phi_limit_reason"]
        assert tok.normalizer_symmetry == "xy_isotropic"
    else:
        assert "wrist_camera" not in meta
    if name == "pen_rot6d_eef":
        assert tok.action_schema["eef_ori_format"] == "rot6d_rows" and meta["action_aug"] is None
    # Recompute the logged validation metric from the checkpoint alone.
    with latest.open("rb") as stream:
        payload = load_checkpoint(stream, pickle_module=dill, map_location="cpu")
    dataset = hydra.utils.instantiate(payload["cfg"].task.tokenizer.dataset)
    val = dataset.get_validation_dataset()
    x = torch.stack([val[i]["action"] for i in range(64)])
    with torch.no_grad():
        metric = prefix_metrics(tok.autoencode(x), x, tok.action_schema or dict(SIM_SCHEMA))
    assert math.isclose(float(metric["arm_prefix_mse"].mean()), last["val_arm_prefix_mse"], rel_tol=2e-3)


def test_stage2_refuses_eef_checkpoint(smoke_runs, capsys):
    """(4) Every Stage-2 entry point refuses an EEF-frame tokenizer."""
    from src.tokenizer.oat.tokenizer import OATTok
    from src.tokenizer.oat.latent_adapter import FrozenOATLatentAdapter
    from src.policy.p2n_ar_classic_base import P2NARClassicBasePolicy
    from src.policy.p2n_ar_modern import P2NARModernPolicy
    import scripts.p2n_launch_utils as launch_utils
    import scripts.train_p2n_latent_flow as latent_flow
    eef = smoke_runs / "mimicgen_eef_so2" / "checkpoints" / "latest.ckpt"
    world = smoke_runs / "mimicgen_world" / "checkpoints" / "latest.ckpt"
    with pytest.raises(ValueError, match="eef_chunk_start"):
        OATTok.from_checkpoint(str(eef))
    tok = OATTok.from_checkpoint(str(eef), expected_action_frame=None)
    world_tok = OATTok.from_checkpoint(str(world))
    FrozenOATLatentAdapter(world_tok)  # positive control
    with pytest.raises(ValueError, match="FrozenOATLatentAdapter"):
        FrozenOATLatentAdapter(tok)
    with pytest.raises(ValueError, match="P2NARClassicBasePolicy"):
        P2NARClassicBasePolicy(shape_meta={"obs": {}, "action": {"shape": [7]}}, obs_encoder=None,
                               action_tokenizer=tok, n_action_steps=8, n_obs_steps=2)
    with pytest.raises(ValueError, match="P2NARModernPolicy"):
        P2NARModernPolicy(shape_meta={"obs": {}, "action": {"shape": [7]}}, action_tokenizer=tok)
    for validate in (launch_utils.validate_tokenizer_source, latent_flow.validate_tokenizer_source):
        with pytest.raises(ValueError, match="eef_chunk_start"):
            validate(OmegaConf.create({"policy": {"tokenizer_checkpoint": str(eef)}}))
    need(LIBERO)
    from scripts.train_policy_variant import main as classic_main
    with pytest.raises(SystemExit):
        classic_main(["--variant", "p2n_ar_classic", "--task", "libero", "--tokenizer", str(eef),
                      "--dataset", LIBERO, "--gpus", "0", "--preflight"])  # preflight: no GPU use
    assert "eef_chunk_start" in capsys.readouterr().err


def test_workspace_validation_switches(tmp_path):
    need(MG_SMOOTH)
    base = RUNS["mimicgen_world"]
    empty = _train(tmp_path / "empty", [*base, "task.tokenizer.dataset.validation_zarr_path=null"], check=False)
    assert empty.returncode != 0 and "validation set is empty" in empty.stderr
    _train(tmp_path / "no_val", [*base, "task.tokenizer.dataset.validation_zarr_path=null",
                                  "training.no_val=true"])
    names = sorted(p.name for p in (tmp_path / "no_val" / "checkpoints").iterdir())
    assert names == ["latest.ckpt"], names


def test_resume_restores_topk_rankings(tmp_path):
    """A resume reloads the rankings of retained top-k checkpoints from logs.json."""
    need(MG_SMOOTH, MG_SMOOTH_VAL)
    run, base = tmp_path / "run", RUNS["mimicgen_world"]
    _train(run, [*base, "training.num_epochs=2"])
    names = sorted(p.name[:7] for p in (run / "checkpoints").glob("ep-*_armmse-*.ckpt"))
    assert names == ["ep-0000", "ep-0001"], names  # k=3 keeps both epochs
    # latest.ckpt holds epoch 1, which a resume repeats, so only epoch 0's ranking
    # is restored; num_epochs=1 then stops before training.
    resumed = _train(run, [*base, "training.num_epochs=1", "training.resume=true"])
    assert "Restored 1 retained checkpoint rankings" in resumed.stdout, resumed.stdout[-2000:]
    assert "Already trained for 1 epochs" in resumed.stdout
