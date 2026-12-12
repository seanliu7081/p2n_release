#!/usr/bin/env python3
"""Train the Stage-1 OAT action tokenizer (train_oattok_so3aug) on one task.

Each --task preset picks an action frame and an augmentation mode; unless given
explicitly, the angle, p and normalizer symmetry then follow the augmentation
mode alone (AUG_DEFAULTS), never the task preset:
  none  -> symmetry none (action_aug null)
  so3   -> the YAML recipe: 30 deg, p 0.6, symmetry none
  so2_z -> 45 deg, p 0.6, xy_isotropic; requires action_frame=eef_chunk_start
Simulation presets: eef_chunk_start + so2_z. Real robots: world, no
augmentation. sink3: world + so3. The YAML defaults stay legacy (world/so3/none),
and every choice is emitted as an explicit override.
--dry-run resolves configuration only, without reading data/checkpoints or
touching GPUs; --preflight also checks the data on CPU. Training runs on the
GPUs listed by --gpus (nvidia-smi indices, any of them); just before launch, a
GPU that does not exist is refused, and so is a busy one unless --allow-busy-gpus.
Additional Hydra overrides follow -- and take precedence; they change only the
keys they name, and the so2_z/frame check applies to the composed run.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.real_robot_tasks import REAL_ROBOT_TASKS, TASK_PRESETS

CONFIG_NAME = 'train_oattok_so3aug'
SIM = dict(frame='eef_chunk_start', aug='so2_z')
REAL = dict(frame='world', aug='none')
PRESETS = {
    'libero': dict(SIM, config='libero/libero10', num_demo=500),
    'mimicgen6': dict(SIM, config='mimicgen/mimicgen6', num_demo=300),
    'mimicgen6_smooth': dict(SIM, config='mimicgen/mimicgen6_smooth', num_demo=300),
    **{task: dict(REAL, config='real_robot/generic', num_demo=int(TASK_PRESETS[task].num_demo))
       for task in REAL_ROBOT_TASKS},
    'sink3': dict(REAL, aug='so3', config='robocasa/sink3', num_demo=600),
}
# Defaults of --aug-max-angle, --aug-p and --normalizer-symmetry, keyed by the
# resolved augmentation mode. so3 is the YAML recipe (train_oattok_so3aug.yaml).
AUG_DEFAULTS = {
    'none': dict(max_angle=None, p=None, symmetry='none'),
    'so3': dict(max_angle=30.0, p=0.6, symmetry='none'),
    'so2_z': dict(max_angle=45.0, p=0.6, symmetry='xy_isotropic'),
}


def compose_config(overrides):
    from hydra import compose, initialize_config_dir
    from src.common.hydra_util import register_new_resolvers
    register_new_resolvers()
    with initialize_config_dir(config_dir=str(ROOT / 'src/config'), version_base=None):
        return compose(config_name=CONFIG_NAME, overrides=list(overrides))


def saved_config(run_dir, read_checkpoint=True):
    """The resumed run's config: .hydra/config.yaml, else the cfg stored in latest.ckpt."""
    from omegaconf import OmegaConf
    if (run_dir / '.hydra/config.yaml').is_file():
        return OmegaConf.load(run_dir / '.hydra/config.yaml')
    if not read_checkpoint:
        return None
    import dill
    from src.common.checkpoint_compat import load_checkpoint
    with open(run_dir / 'checkpoints/latest.ckpt', 'rb') as stream:
        return load_checkpoint(stream, pickle_module=dill, map_location='cpu', weights_only=False)['cfg']


def preflight(cfg):
    """Read the data on CPU: episode count, validation split and action normalizer."""
    import hydra
    from omegaconf import OmegaConf
    dataset = hydra.utils.instantiate(cfg.task.tokenizer.dataset)  # enforces the external-validation rules
    episodes = dataset.replay_buffer.n_episodes
    if episodes != cfg.training.num_demo:
        raise ValueError(f'The training zarr has {episodes} episodes but training.num_demo={cfg.training.num_demo}; '
                         '--num-demo is the expected total episode count and never subsamples')
    # Like the workspace, build the validation set only when validation is on.
    val = None if cfg.training.no_val else dataset.get_validation_dataset()
    if val is not None and len(val) == 0:
        raise ValueError('The validation set is empty; pass --val-ratio, --val-dataset or --no-val')
    action = dataset.get_normalizer()['action'].params_dict
    ds, aug = cfg.task.tokenizer.dataset, cfg.tokenizer.action_aug
    if aug is not None:
        aug = {k: v for k, v in OmegaConf.to_container(aug, resolve=True).items() if k != '_target_'}

    def split(d, path):
        return {'zarr_path': str(Path(path).expanduser().resolve()),
                'episodes': int(d.train_mask.sum()), 'windows': len(d)}
    return {'train': split(dataset, ds.zarr_path),
            'val': None if val is None else split(val, ds.validation_zarr_path or ds.zarr_path),
            'num_demo': int(cfg.training.num_demo), 'no_val': bool(cfg.training.no_val),
            'action_frame': cfg.task.tokenizer.action_frame, 'action_aug': aug,
            'normalizer_symmetry': cfg.task.tokenizer.normalizer_symmetry,
            'action_scale': action['scale'].tolist(), 'action_offset': action['offset'].tolist()}


def main(argv=None):
    from omegaconf import OmegaConf
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index('--') if '--' in argv else len(argv)
    flags, extra = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', choices=tuple(PRESETS), required=True)
    parser.add_argument('--dataset', help='Training zarr; replaces the preset path')
    parser.add_argument('--val-dataset', help='External validation zarr (sets val_ratio=0)')
    parser.add_argument('--val-ratio', type=float, help='Hold out this fraction of the training zarr instead')
    parser.add_argument('--num-demo', type=int, help='Expected total episodes of the training zarr; checked, never subsampled')
    parser.add_argument('--action-frame', choices=('world', 'eef_chunk_start'))
    parser.add_argument('--aug-mode', choices=('none', 'so3', 'so2_z'))
    parser.add_argument('--aug-max-angle', type=float, help='Degrees, in (0, 180]')
    parser.add_argument('--aug-p', type=float)
    parser.add_argument('--normalizer-symmetry', choices=('none', 'xy_isotropic', 'xyz_isotropic'))
    parser.add_argument('--no-val', action='store_true', help='Disable validation and top-k checkpoints')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--batch-size', type=int, help='Per process')
    parser.add_argument('--val-batch-size', type=int)
    parser.add_argument('--num-epochs', type=int)
    parser.add_argument('--grad-accum', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--gpus', help='Distinct GPU indices as nvidia-smi numbers them, e.g. 0,1 or 6; '
                        'required for training')
    parser.add_argument('--allow-busy-gpus', action='store_true',
                        help='Launch even if a selected GPU already has memory in use or load')
    parser.add_argument('--num-processes', type=int, help='Must equal the number of --gpus')
    run_dir = parser.add_mutually_exclusive_group()
    run_dir.add_argument('--output', type=Path, help='Fresh, empty run directory')
    run_dir.add_argument('--resume', type=Path, help='Run directory containing checkpoints/latest.ckpt')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true', help='Check the training data on CPU without training')
    mode.add_argument('--dry-run', action='store_true', help='Print resolved config only; no data/checkpoint/GPU access')
    args = parser.parse_args(flags)
    for field in ('dataset', 'val_dataset', 'output', 'resume'):
        value = getattr(args, field)
        if value is not None:
            resolved = Path(value).expanduser().resolve()
            setattr(args, field, str(resolved) if field in ('dataset', 'val_dataset') else resolved)
    os.chdir(ROOT)

    preset = PRESETS[args.task]
    frame = args.action_frame or preset['frame']
    aug = args.aug_mode or preset['aug']
    defaults = AUG_DEFAULTS[aug]
    symmetry = args.normalizer_symmetry or defaults['symmetry']
    max_angle = args.aug_max_angle if args.aug_max_angle is not None else defaults['max_angle']
    aug_p = args.aug_p if args.aug_p is not None else defaults['p']
    if args.task == 'sink3' and frame == 'eef_chunk_start':
        parser.error('Sink3 actions are in the mobile-base frame while robot0_eef_quat is in the world frame, '
                     'so eef_chunk_start would need a base-frame EEF orientation; use --action-frame world')
    if aug == 'none' and (args.aug_max_angle is not None or args.aug_p is not None):
        modes = 'so3 or so2_z' if frame == 'eef_chunk_start' else \
            'so3 (so2_z also needs --action-frame eef_chunk_start)'
        parser.error(f'--aug-max-angle/--aug-p need an augmentation; pass --aug-mode {modes}')
    if (args.aug_max_angle is not None and not 0 < args.aug_max_angle <= 180) or \
            (args.aug_p is not None and not 0 <= args.aug_p <= 1):
        parser.error('--aug-max-angle must be in (0, 180] and --aug-p in [0, 1]')
    if args.val_dataset and (args.val_ratio or 0) > 0:
        parser.error('Choose one validation source: --val-dataset or --val-ratio > 0')
    gpus = [gpu.strip() for gpu in args.gpus.split(',')] if args.gpus else []
    if not all(gpu.isdigit() for gpu in gpus) or len({int(gpu) for gpu in gpus}) != len(gpus):
        parser.error('--gpus must list distinct GPU indices, e.g. 0,1 or 6')
    gpus = [str(int(gpu)) for gpu in gpus]  # '06' -> '6', as nvidia-smi reports it
    if args.num_processes is not None and args.num_processes != len(gpus):
        parser.error('--num-processes must equal the number of --gpus')
    if not gpus and not (args.dry_run or args.preflight):
        parser.error('--gpus is required for training')
    if any(item.lstrip('+~').startswith('hydra.run.dir=') for item in extra):
        parser.error('Use --output or --resume instead of a hydra.run.dir override')

    generated = [f"task/tokenizer={preset['config']}"]
    if args.task in REAL_ROBOT_TASKS:
        generated.append(f'+real_robot_task={args.task}')
    settings = [('task.tokenizer.action_frame', frame), ('task.tokenizer.normalizer_symmetry', symmetry),
                ('training.num_demo', args.num_demo if args.num_demo is not None else preset['num_demo'])]
    if aug == 'none':
        generated.append('tokenizer.action_aug=null')
    else:
        settings += [('tokenizer.action_aug.axis_mode', aug), ('tokenizer.action_aug.max_angle_deg', max_angle),
                     ('tokenizer.action_aug.p', aug_p)]
    settings.append(('task.tokenizer.dataset.zarr_path', args.dataset))
    if args.val_dataset:
        settings += [('task.tokenizer.dataset.validation_zarr_path', args.val_dataset),
                     ('task.tokenizer.dataset.val_ratio', 0.0)]
    else:
        if args.val_ratio is not None:
            settings.append(('task.tokenizer.dataset.val_ratio', args.val_ratio))
        # A held-out ratio replaces the preset's external validation set, and
        # --no-val drops it so no stale path reaches the config or checkpoint metadata.
        if args.no_val or (args.val_ratio or 0) > 0:
            generated.append('task.tokenizer.dataset.validation_zarr_path=null')
    settings += [('training.no_val', True if args.no_val else None), ('seed', args.seed),
                 ('dataloader.batch_size', args.batch_size), ('val_dataloader.batch_size', args.val_batch_size),
                 ('training.num_epochs', args.num_epochs), ('training.gradient_accumulate_every', args.grad_accum),
                 ('optimizer.learning_rate', args.lr)]
    generated += [f'{key}={json.dumps(value)}' for key, value in settings if value is not None]
    if args.resume:
        generated.append('training.resume=true')
    cfg = compose_config([*generated, *extra])
    # Check the composed run, since overrides after -- take precedence over the flags.
    frames = {key: OmegaConf.select(cfg, f'{key}.action_frame')
              for key in ('task.tokenizer', 'task.tokenizer.dataset', 'tokenizer')}
    final_frame = frames['task.tokenizer'] if len(set(frames.values())) == 1 else frames
    final_aug = OmegaConf.select(cfg, 'tokenizer.action_aug.axis_mode', default=None) or 'none'
    if final_aug == 'so2_z' and set(frames.values()) != {'eef_chunk_start'}:
        origin = ('--aug-mode so2_z' if args.aug_mode == 'so2_z' else
                  f'the {args.task} preset (no --aug-mode given)' if aug == 'so2_z' else 'an override after --')
        parser.error(f'so2_z needs --action-frame eef_chunk_start (resolved: {final_frame}); so2_z came from '
                     f'{origin}. It rotates about the chunk-start EEF z axis, the wrist-camera optical axis. '
                     'In the world frame z is a different axis, and real-robot world-frame actions would rotate '
                     'base-frame positions and body-frame rotations about two different axes. For a world-frame '
                     'run pass --aug-mode none or so3')
    if args.task in REAL_ROBOT_TASKS and final_aug == 'so2_z':  # with an EEF frame, by the check above
        print(f'warning: so2_z on the real-robot task {args.task}: the real wrist-camera/EEF extrinsics are '
              'uncalibrated, so the EEF z axis is not known to be the wrist-camera optical axis', file=sys.stderr)
    validation_path = OmegaConf.select(cfg, 'task.tokenizer.dataset.validation_zarr_path')
    if args.dataset and not args.val_dataset and not args.no_val and validation_path is not None:
        parser.error(f'{args.task} validates on {validation_path}, which pairs with its default training zarr; '
                     'with --dataset pass --val-dataset PATH or --val-ratio R > 0')

    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    output = args.resume or args.output or \
        ROOT / 'output/training' / f"oattok_{args.task}_{frames['task.tokenizer']}_{final_aug}_{stamp}"
    if args.resume:
        if not (args.resume / 'checkpoints/latest.ckpt').is_file():
            parser.error(f'--resume needs {args.resume / "checkpoints/latest.ckpt"}')
        saved = saved_config(args.resume, read_checkpoint=not args.dry_run)
        if saved is None:
            print('note: no .hydra/config.yaml and --dry-run reads no checkpoints; resume compatibility '
                  'is checked by --preflight and at launch', file=sys.stderr)
        else:
            from src.workspace.train_oattok import resume_mismatches
            mismatches = resume_mismatches(saved, cfg)
            if mismatches:
                parser.error('Refusing to resume: the requested run differs from the saved one in\n  '
                             + '\n  '.join(mismatches))
    elif not args.dry_run and output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f'Fresh output directory must be empty: {output}')

    processes = max(len(gpus), 1)
    batch, accum = cfg.dataloader.batch_size, cfg.training.gradient_accumulate_every
    global_batch = f'{batch} x {processes} x {accum} = {batch * processes * accum}'
    if args.dry_run:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        print(f'output = {output}')
        print(f'effective global batch = {global_batch}')
        return cfg
    report = {**preflight(cfg), 'output': str(output), 'effective_global_batch': global_batch}
    print(json.dumps(report, indent=2))
    if args.preflight:
        return report
    from scripts.action_flow_launch_utils import check_gpu_selection
    check_gpu_selection(gpus, args.allow_busy_gpus)
    command = [sys.executable]
    if processes > 1:
        command += ['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', str(processes)]
    command += [str(ROOT / 'scripts/run_workspace.py'), f'--config-name={CONFIG_NAME}', *generated,
                'hydra.run.dir=' + json.dumps(str(output)), *extra]
    # PCI_BUS_ID keeps CUDA indices equal to the nvidia-smi indices checked above.
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=','.join(gpus))
    subprocess.run(command, cwd=str(ROOT), env=env, check=True)


if __name__ == '__main__':
    main()
