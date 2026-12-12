"""CPU-only tests of scripts/train_oattok.py: nothing trains and no GPU is queried.

Tests whose names contain 'preflight' read the local zarrs and need the
action-frame support in src/dataset; the others only compose configs.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_oattok import main  # noqa: E402

LIBERO_SHARED = '/workspace/shared_data/libero/libero10_N500.zarr'


def _forbidden(*args, **kwargs):
    raise AssertionError('this test must not reach this step')


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.chdir(ROOT)  # main() changes directory; restore it afterwards
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setattr('scripts.action_flow_launch_utils.check_gpu_selection', _forbidden)
    monkeypatch.setattr(subprocess, 'run', _forbidden)


def dry_run(*argv):
    return main(['--dry-run', *argv])


def error_of(argv, capsys):
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize('task, name, frame, symmetry, num_demo', [
    ('libero', 'libero10', 'eef_chunk_start', 'xy_isotropic', 500),
    ('mimicgen6', 'mimicgen6', 'eef_chunk_start', 'xy_isotropic', 300),
    ('mimicgen6_smooth', 'mimicgen6_smooth', 'eef_chunk_start', 'xy_isotropic', 300),
    ('fruits_v2', 'real_robot_fruits_v2', 'world', 'none', 49),
])
def test_dry_run_preset_defaults(task, name, frame, symmetry, num_demo, capsys):
    cfg = dry_run('--task', task)
    assert cfg.task.tokenizer.name == name and cfg.training.num_demo == num_demo
    for prefix in ('task.tokenizer', 'task.tokenizer.dataset', 'tokenizer'):
        assert OmegaConf.select(cfg, f'{prefix}.action_frame') == frame
        assert OmegaConf.select(cfg, f'{prefix}.normalizer_symmetry') == symmetry
    aug = cfg.tokenizer.action_aug
    if frame == 'world':  # real-robot preset: no augmentation
        assert aug is None
    else:
        assert (aug.axis_mode, aug.max_angle_deg, aug.p, aug.mode, aug.augment_position) == \
            ('so2_z', 45.0, 0.6, 'conjugate', True)
    out = capsys.readouterr().out
    assert f'action_frame: {frame}' in out and 'effective global batch = 256 x 1 x 1 = 256' in out


def test_real_robot_dataset_split_and_seed():
    cfg = dry_run('--task', 'nut_washer', '--seed', '7')
    ds = cfg.task.tokenizer.dataset
    assert ds._target_ == 'src.dataset.real_robot_dataset.RealRobotZarrDataset'
    assert ds.zarr_path == '/workspace/ysk/zarr/nut_washer_v3_N77.zarr'
    assert (ds.val_ratio, ds.seed, ds.validation_zarr_path) == (0.05, 42, None)
    assert (cfg.training.num_demo, cfg.seed, cfg.training.seed) == (77, 7, 7)
    cfg = dry_run('--task', 'nut_washer_n62')
    ds = cfg.task.tokenizer.dataset
    assert Path(ds.zarr_path).name == 'nut_washer_N62.zarr'
    assert (ds.val_ratio, ds.seed, cfg.training.num_demo) == (0.1, 42, 62)


def test_flag_overrides_and_trailing_hydra_overrides(tmp_path):
    train, val = str((tmp_path / 'train.zarr').resolve()), str((tmp_path / 'val.zarr').resolve())
    cfg = dry_run('--task', 'mimicgen6', '--dataset', train, '--val-dataset', val, '--aug-mode', 'so3',
                  '--aug-max-angle', '180', '--aug-p', '0.3', '--no-val', '--lr', '1e-4', '--num-epochs', '3',
                  '--val-batch-size', '64', '--', 'task.tokenizer.normalizer_symmetry=xyz_isotropic')
    ds, aug = cfg.task.tokenizer.dataset, cfg.tokenizer.action_aug
    assert (ds.zarr_path, ds.validation_zarr_path, ds.val_ratio) == (train, val, 0.0)
    assert (aug.axis_mode, aug.max_angle_deg, aug.p) == ('so3', 180.0, 0.3)
    assert ds.normalizer_symmetry == 'xyz_isotropic'  # the override after -- beats the so3 default
    assert cfg.training.no_val is True and cfg.optimizer.learning_rate == 1e-4
    assert (cfg.training.num_epochs, cfg.val_dataloader.batch_size) == (3, 64)
    cfg = dry_run('--task', 'mimicgen6', '--dataset', train, '--val-ratio', '0.1')
    assert (cfg.task.tokenizer.dataset.validation_zarr_path, cfg.task.tokenizer.dataset.val_ratio) == (None, 0.1)


def _contract(cfg, frame, symmetry):
    for prefix in ('task.tokenizer', 'task.tokenizer.dataset', 'tokenizer'):
        assert OmegaConf.select(cfg, f'{prefix}.action_frame') == frame, prefix
        assert OmegaConf.select(cfg, f'{prefix}.normalizer_symmetry') == symmetry, prefix


def test_defaults_follow_augmentation_mode(capsys):
    """Angle, p and symmetry default from the resolved augmentation, not the task preset."""
    from scripts.train_oattok import compose_config
    cfg = dry_run('--task', 'mimicgen6', '--action-frame', 'world', '--aug-mode', 'none')
    assert cfg.tokenizer.action_aug is None
    _contract(cfg, 'world', 'none')
    # The EEF frame alone does not imply xy_isotropic; an explicit flag always wins.
    cfg = dry_run('--task', 'mimicgen6', '--aug-mode', 'none')
    assert cfg.tokenizer.action_aug is None
    _contract(cfg, 'eef_chunk_start', 'none')
    cfg = dry_run('--task', 'mimicgen6', '--aug-mode', 'so3')
    assert (cfg.tokenizer.action_aug.max_angle_deg, cfg.tokenizer.action_aug.p) == (30.0, 0.6)
    _contract(cfg, 'eef_chunk_start', 'none')
    _contract(dry_run('--task', 'mimicgen6', '--action-frame', 'world', '--aug-mode', 'none',
                      '--normalizer-symmetry', 'xyz_isotropic'), 'world', 'xyz_isotropic')
    _contract(dry_run('--task', 'mimicgen6', '--normalizer-symmetry', 'none'), 'eef_chunk_start', 'none')
    # world + so3 reproduces the YAML recipe exactly (30 deg, p 0.6, no symmetry).
    cfg = dry_run('--task', 'mimicgen6', '--action-frame', 'world', '--aug-mode', 'so3')
    aug = cfg.tokenizer.action_aug
    assert (aug.axis_mode, aug.max_angle_deg, aug.p, aug.mode, aug.augment_position) == \
        ('so3', 30.0, 0.6, 'conjugate', True)
    _contract(cfg, 'world', 'none')
    legacy = compose_config(['task/tokenizer=mimicgen/mimicgen6'])
    for key in ('tokenizer', 'task.tokenizer'):
        assert OmegaConf.to_container(OmegaConf.select(cfg, key), resolve=True) == \
            OmegaConf.to_container(OmegaConf.select(legacy, key), resolve=True), key
    # so2_z: 45 deg, p 0.6, xy_isotropic. On a real robot it needs an explicit
    # EEF frame and warns that the wrist-camera extrinsics are uncalibrated.
    capsys.readouterr()
    cfg = dry_run('--task', 'pen_cabinet', '--action-frame', 'eef_chunk_start', '--aug-mode', 'so2_z')
    aug = cfg.tokenizer.action_aug
    assert (aug.axis_mode, aug.max_angle_deg, aug.p) == ('so2_z', 45.0, 0.6)
    _contract(cfg, 'eef_chunk_start', 'xy_isotropic')
    assert 'uncalibrated' in capsys.readouterr().err
    # The warning follows the composed run, including overrides after --.
    cfg = dry_run('--task', 'pen_cabinet', '--aug-mode', 'so3', '--',
                  'task.tokenizer.action_frame=eef_chunk_start', 'tokenizer.action_aug.axis_mode=so2_z')
    assert cfg.tokenizer.action_aug.axis_mode == 'so2_z' and 'uncalibrated' in capsys.readouterr().err
    for argv in (['--task', 'mimicgen6'], ['--task', 'pen_cabinet', '--action-frame', 'eef_chunk_start']):
        dry_run(*argv)
        assert 'uncalibrated' not in capsys.readouterr().err, argv


def test_no_val_drops_preset_validation_set(tmp_path):
    from src.workspace.train_oattok import TrainOATTokWorkspace
    train = str((tmp_path / 'train.zarr').resolve())
    cfg = dry_run('--task', 'mimicgen6', '--dataset', train, '--no-val')
    ds = cfg.task.tokenizer.dataset
    assert (ds.zarr_path, ds.validation_zarr_path, ds.val_ratio, cfg.training.no_val) == (train, None, 0.0, True)
    assert dry_run('--task', 'mimicgen6', '--no-val').task.tokenizer.dataset.validation_zarr_path is None
    # Checkpoint metadata is built from the same config: no stale validation path.
    workspace = TrainOATTokWorkspace(cfg, output_dir=str(tmp_path / 'run'), lazy_instantiation=False)
    provenance = workspace.checkpoint_metadata()['dataset']
    assert (provenance['zarr_path'], provenance['validation_zarr_path']) == (train, None)


@pytest.mark.parametrize('task', ['libero', 'sink3', 'mimicgen6'])
def test_split_seed_is_independent_of_training_seed(task):
    cfg = dry_run('--task', task, '--seed', '1')
    assert (cfg.seed, cfg.training.seed, cfg.task.tokenizer.dataset.seed) == (1, 1, 42)


@pytest.mark.parametrize('argv, message', [
    (['--dry-run', '--task', 'libero', '--gpus', '6,06'], '--gpus must list distinct GPU indices'),
    (['--dry-run', '--task', 'libero', '--gpus', 'cuda:6'], '--gpus must list distinct GPU indices'),
    (['--dry-run', '--task', 'libero', '--gpus', '0,1', '--num-processes', '1'], '--num-processes must equal'),
    (['--task', 'libero'], '--gpus is required for training'),
    (['--dry-run', '--task', 'mimicgen6', '--dataset', 'other.zarr'], 'pass --val-dataset PATH or --val-ratio'),
    (['--dry-run', '--task', 'mimicgen6', '--val-dataset', 'val.zarr', '--val-ratio', '0.2'], 'one validation source'),
    (['--dry-run', '--task', 'sink3', '--action-frame', 'eef_chunk_start'], 'mobile-base frame'),
    (['--dry-run', '--task', 'libero', '--aug-mode', 'none', '--aug-max-angle', '30'], '--aug-max-angle/--aug-p'),
    (['--dry-run', '--task', 'fruits', '--aug-p', '0.5'],
     '--aug-mode so3 (so2_z also needs --action-frame eef_chunk_start)'),
    (['--dry-run', '--task', 'pen_cabinet', '--aug-mode', 'so2_z'],
     'so2_z needs --action-frame eef_chunk_start (resolved: world); so2_z came from --aug-mode so2_z'),
    (['--dry-run', '--task', 'mimicgen6', '--action-frame', 'world', '--aug-mode', 'so2_z'],
     'so2_z needs --action-frame eef_chunk_start (resolved: world)'),
    (['--dry-run', '--task', 'mimicgen6', '--action-frame', 'world'],
     'so2_z needs --action-frame eef_chunk_start (resolved: world); so2_z came from the mimicgen6 preset'),
    # Overrides after -- are checked on the composed config as well.
    (['--dry-run', '--task', 'mimicgen6', '--', 'task.tokenizer.action_frame=world'],
     'so2_z needs --action-frame eef_chunk_start (resolved: world)'),
    (['--dry-run', '--task', 'mimicgen6', '--action-frame', 'world', '--aug-mode', 'so3', '--',
      'tokenizer.action_aug.axis_mode=so2_z'], 'so2_z came from an override after --'),
])
def test_errors(argv, message, monkeypatch, capsys):
    monkeypatch.setattr('scripts.train_oattok.preflight', _forbidden)
    assert message in error_of(argv, capsys)


def test_dry_run_prints_effective_global_batch(capsys):
    dry_run('--task', 'libero', '--gpus', '0,1', '--batch-size', '128', '--grad-accum', '2')
    assert 'effective global batch = 128 x 2 x 2 = 512' in capsys.readouterr().out


def test_output_and_resume_dir_checks(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr('scripts.train_oattok.preflight', _forbidden)
    (tmp_path / 'old.txt').touch()
    assert 'must be empty' in error_of(['--task', 'libero', '--preflight', '--output', str(tmp_path)], capsys)
    assert 'checkpoints/latest.ckpt' in error_of(['--dry-run', '--task', 'libero', '--resume', str(tmp_path)], capsys)


def test_resume_refuses_changed_action_frame(tmp_path, monkeypatch, capsys):
    run = (tmp_path / 'run').resolve()
    (run / 'checkpoints').mkdir(parents=True)
    (run / 'checkpoints/latest.ckpt').touch()  # placeholder; .hydra/config.yaml is read first
    (run / '.hydra').mkdir()
    saved = dry_run('--task', 'mimicgen6_smooth')
    OmegaConf.save(saved, run / '.hydra/config.yaml')
    capsys.readouterr()
    cfg = dry_run('--task', 'mimicgen6_smooth', '--resume', str(run))
    assert cfg.training.resume is True and f'output = {run}' in capsys.readouterr().out
    saved.task.tokenizer.action_frame = 'world'
    OmegaConf.save(saved, run / '.hydra/config.yaml')
    # A real launch request is refused before any data read, GPU query or launch.
    monkeypatch.setattr('scripts.train_oattok.preflight', _forbidden)
    err = error_of(['--task', 'mimicgen6_smooth', '--resume', str(run), '--gpus', '0'], capsys)
    assert 'Refusing to resume' in err and 'task.tokenizer.action_frame' in err


def test_resume_falls_back_to_checkpoint_cfg(tmp_path, monkeypatch, capsys):
    import dill
    import torch
    run = (tmp_path / 'run').resolve()
    (run / 'checkpoints').mkdir(parents=True)
    saved = OmegaConf.create(OmegaConf.to_container(dry_run('--task', 'pen_cabinet'), resolve=True))
    saved.tokenizer.action_aug = {'axis_mode': 'so3', 'max_angle_deg': 30.0, 'p': 0.6}
    torch.save({'cfg': saved, 'state_dicts': {}, 'pickles': {}}, run / 'checkpoints/latest.ckpt', pickle_module=dill)
    monkeypatch.setattr('scripts.train_oattok.preflight', _forbidden)
    err = error_of(['--task', 'pen_cabinet', '--resume', str(run), '--preflight'], capsys)
    assert 'Refusing to resume' in err and 'tokenizer.action_aug' in err
    # --dry-run never reads the checkpoint, so it cannot check compatibility.
    assert dry_run('--task', 'pen_cabinet', '--resume', str(run)).training.resume is True
    assert 'checked by --preflight and at launch' in capsys.readouterr().err


def test_preflight_mimicgen6_smooth_defaults(capsys):
    report = main(['--task', 'mimicgen6_smooth', '--preflight'])
    assert json.loads(capsys.readouterr().out) == report
    train, val = report['train'], report['val']
    assert (train['episodes'], val['episodes']) == (300, 30) and train['windows'] > 0 and val['windows'] > 0
    assert Path(train['zarr_path']).name == 'mimicgen6_smooth_N50.zarr'
    assert Path(val['zarr_path']).name == 'mimicgen6_smooth_val.zarr'
    assert (report['action_frame'], report['normalizer_symmetry']) == ('eef_chunk_start', 'xy_isotropic')
    assert report['action_aug']['axis_mode'] == 'so2_z'
    scale, offset = report['action_scale'], report['action_offset']
    assert len(scale) == len(offset) == 7
    # xy_isotropic: one radial scale and a zero offset per xy pair (position, rotation).
    assert scale[0] == scale[1] and scale[3] == scale[4]
    assert offset[0] == offset[1] == offset[3] == offset[4] == 0
    assert report['effective_global_batch'] == '256 x 1 x 1 = 256'


def test_preflight_libero_shared_dataset():
    report = main(['--task', 'libero', '--preflight', '--dataset', LIBERO_SHARED])
    train, val = report['train'], report['val']
    assert train['zarr_path'] == val['zarr_path'] == str(Path(LIBERO_SHARED).resolve())
    assert train['episodes'] + val['episodes'] == 500 and val['episodes'] > 0 and val['windows'] > 0
    assert report['action_frame'] == 'eef_chunk_start'
    report = main(['--task', 'libero', '--preflight', '--dataset', LIBERO_SHARED, '--val-ratio', '0', '--no-val'])
    assert report['val'] is None and report['no_val'] and report['train']['episodes'] == 500


def test_preflight_rejects_wrong_num_demo():
    with pytest.raises(ValueError, match='never subsamples'):
        main(['--task', 'mimicgen6_smooth', '--preflight', '--num-demo', '299'])


# Any GPU index is accepted; existence and load are checked by check_gpu_selection at launch.
@pytest.mark.parametrize('flags, expected_gpus, expected_allow_busy', [
    (['--gpus', '0,1'], ['0', '1'], False),
    (['--gpus', '6, 07', '--allow-busy-gpus'], ['6', '7'], True),
])
def test_preflight_then_launch_command(tmp_path, monkeypatch, flags, expected_gpus, expected_allow_busy):
    calls = []
    monkeypatch.setattr('scripts.action_flow_launch_utils.check_gpu_selection',
                        lambda gpus, allow_busy: calls.append((gpus, allow_busy)))
    monkeypatch.setattr(subprocess, 'run', lambda command, **kwargs: calls.append((command, kwargs)))
    output = (tmp_path / 'run').resolve()
    main(['--task', 'mimicgen6_smooth', *flags, '--output', str(output), '--', 'training.num_epochs=2'])
    (gpus, allow_busy), (command, kwargs) = calls
    assert gpus == expected_gpus and allow_busy is expected_allow_busy
    assert command[:6] == [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', '2']
    assert command[6:8] == [str(ROOT / 'scripts/run_workspace.py'), '--config-name=train_oattok_so3aug']
    assert {'task/tokenizer=mimicgen/mimicgen6_smooth', 'tokenizer.action_aug.axis_mode="so2_z"',
            'task.tokenizer.action_frame="eef_chunk_start"', 'training.num_demo=300'} <= set(command)
    assert command[-2:] == ['hydra.run.dir=' + json.dumps(str(output)), 'training.num_epochs=2']
    assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == ','.join(expected_gpus)
    assert kwargs['env']['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID' and kwargs['cwd'] == str(ROOT) and kwargs['check']
