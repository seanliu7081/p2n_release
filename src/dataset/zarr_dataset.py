import torch
import numpy as np
import copy
import hashlib
import os
import zarr

from src.common.pytorch_util import dict_apply
from src.common.replay_buffer import ReplayBuffer
from src.common.seq_sampler import (
    SequenceSampler, get_val_mask, downsample_mask)
from src.model.common.normalizer import LinearNormalizer
from src.dataset.base_dataset import BaseDataset
from src.common.action_frame import (
    ORIENTATION_FORMATS, fit_action_normalizer, orientation_to_matrix,
    resolve_contract, world_to_chunk_eef)

from typing import Dict, Optional, List


def is_numeric_dtype(x):
    return x.dtype.kind in 'biuf'  # bool, int, uint, float


class ZarrDataset(BaseDataset):
    def __init__(
        self,
        zarr_path: str,
        obs_keys: List[str] = [],
        action_key: str = 'action',
        n_obs_steps: int = 2,
        n_action_steps: int = 16,
        seed: int = 42,
        val_ratio: float = 0.0,
        max_train_episodes: Optional[int] = None,
        action_frame: str = 'world',
        action_schema: Optional[dict] = None,
        normalizer_symmetry: str = 'none',
        validation_zarr_path: Optional[str] = None,
    ):
        """action_frame/action_schema/normalizer_symmetry: see
        src/common/action_frame.py; the defaults keep the original behavior.
        validation_zarr_path: a separate held-out zarr (requires val_ratio=0);
        get_validation_dataset() then samples it instead of a split.
        """
        super().__init__()
        assert n_obs_steps + n_action_steps > 0, "should have at least one frame"
        action_frame, action_schema, normalizer_symmetry = resolve_contract(
            action_frame, action_schema, normalizer_symmetry)
        if validation_zarr_path is not None and val_ratio != 0:
            raise ValueError("validation_zarr_path requires val_ratio=0 "
                             f"(got {val_ratio}); use one validation source")
        # The chunk-start orientation is read from the replay buffer only;
        # it is never an observation of the tokenizer.
        eef_ori_key = (action_schema['eef_ori_key']
                       if action_frame == 'eef_chunk_start' else None)
        keys = [action_key, *obs_keys]
        if eef_ori_key is not None and eef_ori_key not in keys:
            keys.append(eef_ori_key)

        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path, keys=keys,
        )
        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes,
            val_ratio=val_ratio,
            seed=seed,
        )
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask,
            max_n=max_train_episodes,
            seed=seed,
        )

        pad_before = max(n_obs_steps - 1, 0)
        pad_after = max(n_action_steps - 1, 0)
        seq_len = pad_before + 1 + pad_after
        self.seq_sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=seq_len,
            pad_before=pad_before,
            pad_after=pad_after,
            episode_mask=train_mask
        )

        # text observation keys
        sample0 = self.seq_sampler.sample_sequence(0)
        numeric_obs_keys = []
        text_obs_keys = []
        for k in obs_keys:
            if is_numeric_dtype(sample0[k]):
                numeric_obs_keys.append(k)
            else:
                text_obs_keys.append(k)

        self.train_mask = train_mask
        # Validation views replace train_mask; keep the fitting split unchanged.
        self.normalization_train_mask = train_mask.copy()
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.seq_len = seq_len
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.obs_keys = obs_keys
        self.numeric_obs_keys = numeric_obs_keys
        self.text_obs_keys = text_obs_keys
        self.action_key = action_key
        self.zarr_path = zarr_path
        self.validation_zarr_path = validation_zarr_path
        self.action_frame = action_frame
        self.action_schema = action_schema
        self.normalizer_symmetry = normalizer_symmetry
        self.eef_ori_key = eef_ori_key
        self.forbid_normalizer = False
        self._check_contract_data()

    def _check_contract_data(self):
        schema = self.action_schema
        if schema is None:
            return
        action_dim = self.replay_buffer[self.action_key].shape[-1]
        needed = max(schema['pos_slice'][1], schema['rot_slice'][1],
                     (schema['gripper_index'] or 0) + 1)
        if action_dim < needed:
            raise ValueError(f"action_schema needs {needed} action dims, data has {action_dim}")
        if self.eef_ori_key is not None:
            width = ORIENTATION_FORMATS[schema['eef_ori_format']]
            shape = self.replay_buffer[self.eef_ori_key].shape
            if shape[-1] != width:
                raise ValueError(f"{self.eef_ori_key} has shape {shape}, expected "
                                 f"{width} values for {schema['eef_ori_format']}")

    def get_validation_dataset(self):
        if self.validation_zarr_path is not None:
            return self._external_validation_dataset()
        val_set = copy.copy(self)
        val_set.seq_sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.seq_len,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=~self.train_mask
        )
        val_set.train_mask = ~self.train_mask
        return val_set
    

    def _external_validation_dataset(self):
        """Held-out zarr with the same sampling and frame; never fits a normalizer."""
        check_external_validation(self.zarr_path, self.validation_zarr_path)
        val_set = type(self)(
            zarr_path=self.validation_zarr_path, obs_keys=self.obs_keys,
            action_key=self.action_key, n_obs_steps=self.n_obs_steps,
            n_action_steps=self.n_action_steps, val_ratio=0.0,
            action_frame=self.action_frame, action_schema=self.action_schema,
            normalizer_symmetry=self.normalizer_symmetry)
        val_set.forbid_normalizer = True
        if not demo_names_comparable(self.zarr_path, self.validation_zarr_path):
            # Without demo names, at least refuse byte-identical episodes.
            train_hashes = set(episode_action_hashes(self.replay_buffer, self.action_key))
            shared = [i for i, h in enumerate(episode_action_hashes(
                val_set.replay_buffer, val_set.action_key)) if h in train_hashes]
            if shared:
                raise ValueError(f"Validation episodes {shared[:10]} duplicate training episodes")
        return val_set

    def _check_normalizer_allowed(self):
        if self.forbid_normalizer:
            raise RuntimeError("get_normalizer() on an external validation set is forbidden; "
                               "fit the normalizer on the training zarr")

    def training_action_windows(self):
        """Every training window's action chunk in the tokenizer's frame.

        Uses a fresh sampler on normalization_train_mask with the same padding
        as __getitem__; all steps (including edge padding) are transformed with
        the orientation at the window's first action step.
        """
        sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, sequence_length=self.seq_len,
            pad_before=self.pad_before, pad_after=self.pad_after,
            episode_mask=self.normalization_train_mask)
        indices = np.asarray(sampler.indices)
        if len(indices) == 0:
            raise ValueError("Normalization needs at least one training window")
        start = max(self.n_obs_steps - 1, 0)
        steps = np.arange(start, start + self.n_action_steps)
        buffer_start, buffer_end, sample_start = indices[:, 0], indices[:, 1], indices[:, 2]
        offset = np.clip(steps[None, :] - sample_start[:, None], 0,
                         (buffer_end - buffer_start)[:, None] - 1)
        frames = buffer_start[:, None] + offset
        actions = np.asarray(self.replay_buffer[self.action_key][:])[frames]
        if self.action_frame == 'eef_chunk_start':
            orientation = np.asarray(self.replay_buffer[self.eef_ori_key][:])[frames[:, 0]]
            rotation = orientation_to_matrix(orientation, self.action_schema['eef_ori_format'])
            actions = world_to_chunk_eef(actions, rotation, self.action_schema)
        return actions

    def _fit_action_field(self, normalizer, frame_selection, mode='limits', **kwargs):
        """Shared by every tokenizer dataset class (including real-robot)."""
        if self.action_frame == 'world' and self.normalizer_symmetry == 'none':
            # Original behavior: fit on training frames.
            normalizer.fit(
                data={'action': self.replay_buffer[self.action_key][frame_selection]},
                last_n_dims=1, mode=mode, **kwargs,
            )
            return
        normalizer['action'] = fit_action_normalizer(
            self.training_action_windows(), self.action_schema,
            self.normalizer_symmetry, mode=mode, **kwargs)

    def get_normalizer(self, mode='limits', **kwargs):
        """Fit on training episodes, including when called on a validation view."""
        self._check_normalizer_allowed()
        episode_ends = np.asarray(self.replay_buffer.episode_ends)
        episode_lengths = np.diff(np.concatenate(([0], episode_ends)))
        frame_mask = np.repeat(self.normalization_train_mask, episode_lengths)
        if not frame_mask.any():
            raise ValueError("Normalization needs at least one training frame")

        frame_selection = slice(None) if frame_mask.all() else frame_mask
        fields = {
            'action': self.action_key,
            **{k: k for k in self.numeric_obs_keys}
        }
        normalizer = LinearNormalizer()
        # Fit one field at a time to avoid keeping filtered copies of all cameras.
        for name, key in fields.items():
            if name == 'action':
                self._fit_action_field(normalizer, frame_selection, mode=mode, **kwargs)
                continue
            normalizer.fit(
                data={name: self.replay_buffer[key][frame_selection]},
                last_n_dims=1, mode=mode, **kwargs,
            )
        return normalizer
    

    def __len__(self):
        return len(self.seq_sampler)
    

    def _sample_to_data(self, sample):
        To = self.n_obs_steps
        Ta = self.n_action_steps

        obs = {}
        for k in self.numeric_obs_keys:
            if sample[k].dtype.kind == 'f': # floatX -> float32
                obs[k] = sample[k][:To].astype(np.float32)
            else:                           # remain the same dtype
                obs[k] = sample[k][:To]
        for k in self.text_obs_keys:
            obs[k] = sample[k][0]           # every frame is the same

        start = max(To - 1, 0)
        end = start + Ta
        act = sample[self.action_key][start:end].astype(np.float32)
        assert np.allclose(act, sample[self.action_key][-Ta:]), "action mismatch"
        if self.action_frame == 'eef_chunk_start':
            rotation = orientation_to_matrix(
                sample[self.eef_ori_key][start], self.action_schema['eef_ori_format'])
            act = world_to_chunk_eef(act, rotation, self.action_schema)

        return {'obs': obs, 'action': act}
    

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.seq_sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)

        # torch_data = dict_apply(data, lambda x: torch.from_numpy(x))
        torch_obs = {}
        for k, v in data['obs'].items():
            if isinstance(v, np.ndarray) and is_numeric_dtype(v):
                torch_obs[k] = torch.from_numpy(v)
            elif isinstance(v, bytes):
                torch_obs[k] = v.decode('utf-8')
            else:
                torch_obs[k] = v
        torch_act = torch.from_numpy(data['action'])
        return {'obs': torch_obs, 'action': torch_act}


def _root_attrs(path):
    return dict(zarr.open(os.path.expanduser(str(path)), mode='r').attrs)


def demo_names_comparable(train_path, val_path):
    return all('demo_names_by_task' in _root_attrs(p) for p in (train_path, val_path))


def check_external_validation(train_path, val_path):
    """Refuse a validation zarr that is the training zarr, was built differently,
    or shares demonstrations with it."""
    train_real = os.path.realpath(os.path.expanduser(str(train_path)))
    val_real = os.path.realpath(os.path.expanduser(str(val_path)))
    if train_real == val_real:
        raise ValueError(f"validation_zarr_path is the training zarr: {val_real}")
    train, val = _root_attrs(train_real), _root_attrs(val_real)
    for key in ('smoothing', 'task_names'):
        if train.get(key) != val.get(key):
            raise ValueError(f"Training and validation zarrs differ in {key}: "
                             f"{train.get(key)!r} vs {val.get(key)!r}")
    if 'demo_names_by_task' in train and 'demo_names_by_task' in val:
        a, b = train['demo_names_by_task'], val['demo_names_by_task']
        overlap = {task: sorted(set(a.get(task, [])) & set(b.get(task, [])))
                   for task in set(a) | set(b)}
        overlap = {task: names for task, names in overlap.items() if names}
        if overlap:
            preview = {task: names[:5] for task, names in sorted(overlap.items())}
            raise ValueError(f"Validation demos overlap training demos: {preview}")


def episode_action_hashes(replay_buffer, action_key):
    actions = np.asarray(replay_buffer[action_key][:])
    ends = np.asarray(replay_buffer.episode_ends[:])
    starts = np.concatenate(([0], ends[:-1]))
    return [hashlib.sha1(np.ascontiguousarray(actions[s:e]).tobytes()).hexdigest()
            for s, e in zip(starts, ends)]
