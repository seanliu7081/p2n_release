if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import os
import math
import dill
import hydra
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
import pathlib
import copy
import tqdm
from accelerate import Accelerator
from accelerate.utils import (
    set_seed as accelerate_set_seed, DistributedDataParallelKwargs)
from typing import Union

from src.common.action_frame import (
    SCHEMA_DEFAULTS, plain, prefix_metrics, rotate_about_z)
from src.common.checkpoint_compat import load_checkpoint
from src.workspace.base_workspace import BaseWorkspace
from src.dataset.base_dataset import BaseDataset
from src.common.checkpoint_util import TopKCheckpointManager
from src.common.json_logger import JsonLogger
from src.common.pytorch_util import dict_apply
from src.common.hydra_util import register_new_resolvers
from src.model.common.lr_scheduler import get_scheduler
from src.model.common.misc import get_generator, detect_bf16_support
from src.tokenizer.oat.tokenizer import OATTok

register_new_resolvers()

# Settings that must not change when a run is resumed.
RESUME_KEYS = ('task.tokenizer.dataset', 'task.tokenizer.action_frame',
               'tokenizer.action_aug', 'task.tokenizer.normalizer_symmetry')
SO2_PROBE_ANGLES_DEG = tuple(45.0 * k for k in range(1, 8))


def _resume_view(cfg, key):
    """Resolved value with the pre-contract defaults filled in, so runs started
    before the action-frame contract compare equal to the world/so3 recipe."""
    value = OmegaConf.select(cfg, key, default=None)
    value = OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
    if key == 'task.tokenizer.action_frame':
        return value or 'world'
    if key == 'task.tokenizer.normalizer_symmetry':
        return value or 'none'
    if key == 'tokenizer.action_aug' and isinstance(value, dict):
        return {'axis_mode': 'so3', **value}
    if key == 'task.tokenizer.dataset' and isinstance(value, dict):
        value = {'validation_zarr_path': None, 'action_frame': 'world',
                 'normalizer_symmetry': 'none', 'max_train_episodes': None, **value}
        if value['action_frame'] == 'world' and value['normalizer_symmetry'] == 'none':
            value.pop('action_schema', None)  # unused by the original recipe
    return value


def resume_mismatches(saved_cfg, new_cfg):
    """Human-readable differences in dataset, frame, augmentation and normalizer."""
    out = []
    for key in RESUME_KEYS:
        saved, new = _resume_view(saved_cfg, key), _resume_view(new_cfg, key)
        if saved != new:
            out.append(f'{key}: saved {saved!r} != requested {new!r}')
    return out


class TrainOATTokWorkspace(BaseWorkspace):
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg: OmegaConf, output_dir=None, lazy_instantiation=True):
        super().__init__(cfg, output_dir=output_dir)
        """
        Lazy instantiation allows deferring model, optimizer, and ema creation
        until after the seed has been set and the accelerator device has been chosen.
        1. If lazy_instantiation is False, model, optimizer, and ema are created immediately.
           This is useful for checkpoint loading, where we need to create the model
           before loading the state dict.
        2. If lazy_instantiation is True, model, optimizer, and ema are created in run().
           This is useful for normal training, where we want to seed the creation of these
           objects.
        """
        if lazy_instantiation:
            self.model = None
            self.ema_model = None
            self.optimizer = None
        else:
            self.model = hydra.utils.instantiate(cfg.tokenizer)
            if cfg.training.use_ema:
                self.ema_model = copy.deepcopy(self.model)
            self.optimizer = self.model.get_optimizer(**cfg.optimizer)
        self.global_step = 0
        self.epoch = 0

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        # configure accelerator
        accelerator = Accelerator(
            log_with="wandb",
            kwargs_handlers=[
                DistributedDataParallelKwargs(
                    find_unused_parameters=False,
                )
            ],
            gradient_accumulation_steps=cfg.training.gradient_accumulate_every,
            mixed_precision="bf16" if cfg.training.allow_bf16 and detect_bf16_support() else "no",
        )
        device = accelerator.device

        # set seed
        seed = int(cfg.training.seed)
        accelerate_set_seed(seed, device_specific=True)

        # configure model, ema, optimizer, and torch generator, after seeding
        self.model: OATTok = hydra.utils.instantiate(cfg.tokenizer)
        self.ema_model = None
        if cfg.training.use_ema:
            self.ema_model = copy.deepcopy(self.model)
        self.optimizer = self.model.get_optimizer(**cfg.optimizer)
        torch_generator = get_generator(seed=seed, device=device)
        
        # configure dataset
        dataset: BaseDataset = hydra.utils.instantiate(
            cfg.task.tokenizer.dataset)
        self._check_contract(dataset)
        schema = getattr(dataset, 'action_schema', None) or dict(SCHEMA_DEFAULTS)
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        no_val = bool(OmegaConf.select(cfg, 'training.no_val', default=False))
        val_dataloader = None
        if not no_val:
            val_dataset = dataset.get_validation_dataset()
            if len(val_dataset) == 0:
                raise ValueError(
                    'The validation set is empty: set dataset.val_ratio > 0 or '
                    'dataset.validation_zarr_path, or training.no_val=true to train '
                    'without validation and top-k checkpoints')
            val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        # configure normalizer
        normalizer = dataset.get_normalizer()
        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        # configure checkpoint
        if accelerator.is_main_process:
            topk_cfg = OmegaConf.to_container(cfg.checkpoint.topk, resolve=True)
            if no_val:
                topk_cfg['k'] = 0
            topk_manager = TopKCheckpointManager(
                save_dir=os.path.join(self.output_dir, "checkpoints"),
                **topk_cfg
            )

        # resume training
        if cfg.training.resume:
            latest_ckpt_path = self.get_checkpoint_path()
            if latest_ckpt_path.is_file():
                accelerator.print(f"Resuming from checkpoint {latest_ckpt_path}")
                with latest_ckpt_path.open('rb') as stream:
                    payload = load_checkpoint(stream, pickle_module=dill, map_location='cpu')
                mismatches = resume_mismatches(payload['cfg'], cfg)
                if mismatches:
                    raise ValueError('Refusing to resume with changed settings:\n  '
                                     + '\n  '.join(mismatches))
                self.load_payload(payload)
                if accelerator.is_main_process:
                    restored = topk_manager.restore_from_logs(
                        os.path.join(self.output_dir, 'logs.json'), self.epoch)
                    accelerator.print(f"Restored {restored} retained checkpoint rankings")
                if self.epoch >= cfg.training.num_epochs:
                    accelerator.print(f"Already trained for {self.epoch} epochs. Exiting.")
                    return

        # prepare with accelerator
        (
            train_dataloader,
            self.model,
            self.optimizer,
        ) = accelerator.prepare(
            train_dataloader,
            self.model,
            self.optimizer,
        )
        if val_dataloader is not None:
            val_dataloader = accelerator.prepare(val_dataloader)
        if cfg.training.use_ema:
            self.ema_model = accelerator.prepare(self.ema_model)
            ema = hydra.utils.instantiate(cfg.ema, model=accelerator.unwrap_model(self.ema_model))

        # configure lr scheduler
        len_train_dataloader = len(train_dataloader)
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                len_train_dataloader * cfg.training.num_epochs) \
                    // cfg.training.gradient_accumulate_every,
            # pytorch assumes stepping LRScheduler every epoch
            # however huggingface diffusers steps it every batch
            last_epoch=self.global_step-1
        )

        # configure logging
        wandb_cfg = OmegaConf.to_container(cfg.logging, resolve=True)
        wandb_cfg.pop("project")
        wandb_cfg['dir'] = str(self.output_dir)
        accelerator.init_trackers(
            project_name=cfg.logging.project,
            config=OmegaConf.to_container(cfg, resolve=True),
            init_kwargs={"wandb": wandb_cfg}
        )
        if accelerator.is_main_process:
            accelerator.get_tracker("wandb").run.config.update({
                "output_dir": str(self.output_dir)
            })

        # training loop
        with JsonLogger(os.path.join(self.output_dir, 'logs.json')) as json_logger:
            while self.epoch < cfg.training.num_epochs:

                if accelerator.is_main_process:
                    step_log = dict()

                # model to train mode
                self.model.train()
                if cfg.training.use_ema:
                    self.ema_model.train()

                loss_info = torch.zeros(2, device=device)   # [total loss, total batch_size]
                with tqdm.tqdm(
                    train_dataloader, 
                    desc=f"Training epoch {self.epoch}",
                    leave=False, 
                    disable=not accelerator.is_local_main_process,
                    mininterval=cfg.training.tqdm_interval_sec
                ) as tepoch:

                    for batch_idx, batch in enumerate(tepoch):
                        with accelerator.accumulate(self.model):
                            # device transfer
                            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))

                            # forward pass
                            with accelerator.autocast():
                                loss = self.model(batch)

                            # backward pass
                            accelerator.backward(loss)

                            # log loss
                            batch_size = batch['action'].shape[0]
                            loss_info[0] += loss.item() * batch_size
                            loss_info[1] += batch_size

                            # step optimizer
                            if accelerator.sync_gradients:
                                # clip grad norm
                                if cfg.training.max_grad_norm is not None:
                                    accelerator.clip_grad_norm_(
                                        self.model.parameters(), 
                                        cfg.training.max_grad_norm
                                    )
                            
                                self.optimizer.step()
                                self.optimizer.zero_grad(set_to_none=True)
                                lr_scheduler.step()

                                # update ema
                                if cfg.training.use_ema:
                                    ema.step(accelerator.unwrap_model(self.model))

                            # logging
                            is_last_batch = (batch_idx == (len_train_dataloader-1))
                            if accelerator.is_main_process:
                                loss_cpu = loss.item()
                                tepoch.set_postfix(loss=loss_cpu, refresh=False)
                                step_log = {
                                    'train_loss': loss_cpu,
                                    'global_step': self.global_step,
                                    'epoch': self.epoch,
                                    'lr': lr_scheduler.get_last_lr()[0],
                                }
                                if not is_last_batch:
                                    accelerator.log(step_log, step=self.global_step)
                                    json_logger.log(step_log)

                            # increment global step
                            if not is_last_batch:
                                self.global_step += 1

                            # break if reach max training steps
                            if (cfg.training.max_train_steps is not None) \
                                and batch_idx >= (cfg.training.max_train_steps-1):
                                break

                # at the end of each epoch
                # replace train_loss with epoch average
                accelerator.wait_for_everyone()
                loss_info = accelerator.reduce(loss_info, reduction='sum')
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    step_log['train_loss'] = (loss_info[0] / loss_info[1]).item()

                # ========= eval for this epoch ==========
                tokenizer = accelerator.unwrap_model(self.model)
                if cfg.training.use_ema:
                    tokenizer = accelerator.unwrap_model(self.ema_model)
                tokenizer.eval()

                # validation: per-sample metrics, gathered across processes
                # (gather_for_metrics drops the padding duplicates)
                run_eval = val_dataloader is not None and (
                    (self.epoch % cfg.training.val_every) == 0
                    or (self.epoch % cfg.training.sample_every) == 0)
                if run_eval:
                    metrics = self._evaluate(tokenizer, val_dataloader, accelerator, cfg, schema)
                    if accelerator.is_main_process:
                        step_log.update(metrics)

                # checkpoint
                if accelerator.is_main_process and (self.epoch % cfg.training.checkpoint_every) == 0:
                    # unwrap
                    model_ddp = self.model
                    self.model = accelerator.unwrap_model(self.model)
                    if cfg.training.use_ema:
                        ema_model_ddp = self.ema_model
                        self.ema_model = accelerator.unwrap_model(self.ema_model)

                    # checkpointing
                    if cfg.checkpoint.save_last_ckpt:
                        self.save_checkpoint()
                    if cfg.checkpoint.save_last_snapshot:
                        self.save_snapshot()

                    # sanitize metric names
                    metric_dict = dict()
                    for key, value in step_log.items():
                        new_key = key.replace('/', '_')
                        metric_dict[new_key] = value

                    # We can't copy the last checkpoint here
                    # since save_checkpoint uses threads.
                    # therefore at this point the file might have been empty!
                    monitor = metric_dict.get(topk_manager.monitor_key)
                    topk_ckpt_path = None
                    if monitor is not None and not math.isfinite(monitor):
                        accelerator.print(f"Skipping top-k: {topk_manager.monitor_key}={monitor}")
                    else:
                        topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)
                    if topk_ckpt_path is not None:
                        self.save_checkpoint(path=topk_ckpt_path)

                    # restore
                    self.model = model_ddp
                    if cfg.training.use_ema:
                        self.ema_model = ema_model_ddp

                # end of epoch
                # log of last step is combined with validation and rollout
                if accelerator.is_main_process:
                    accelerator.log(step_log, step=self.global_step)
                    json_logger.log(step_log)

                # increment epoch and global step
                self.epoch += 1
                self.global_step += 1

        # clean up
        accelerator.wait_for_everyone()
        accelerator.end_training()

    def _check_contract(self, dataset):
        """The tokenizer and its dataset must declare the same action contract."""
        for name, default in (('action_frame', 'world'), ('normalizer_symmetry', 'none'),
                              ('action_schema', None)):
            a = getattr(self.model, name, default)
            b = getattr(dataset, name, default)
            if a != b:
                raise ValueError(f'tokenizer.{name}={a!r} differs from dataset {name}={b!r}; '
                                 f'set task.tokenizer.{name} once for both')

    @torch.no_grad()
    def _evaluate(self, tokenizer, val_dataloader, accelerator, cfg, schema):
        """Raw-unit reconstruction metrics on the validation set.

        val_arm_prefix_mse (top-k monitor): arm dims, first 8 steps.
        val_reconst_mse_so2_rot (eef_chunk_start only): each chunk rotated about
        the chunk-start EEF z axis on a fixed angle grid, so it consumes no
        random numbers. In other frames a z rotation is a different perturbation
        (and mixes base and body axes on real-robot data), so it is not logged.
        """
        device = accelerator.device
        so2_probe = getattr(tokenizer, 'action_frame', 'world') == 'eef_chunk_start'
        collected = {}
        with tqdm.tqdm(
            val_dataloader,
            desc=f"Validation epoch {self.epoch}",
            leave=False,
            disable=not accelerator.is_local_main_process,
            mininterval=cfg.training.tqdm_interval_sec
        ) as tepoch:
            for batch_idx, batch in enumerate(tepoch):
                samples = batch['action'].to(device, non_blocking=True)
                latents, _ = tokenizer.encode(samples)
                nrecons = tokenizer.decoder(
                    latents, eval_keep_k=[latents.shape[1]] * latents.shape[0])
                nsamples = tokenizer.normalizer['action'].normalize(samples)
                recons = tokenizer.normalizer['action'].unnormalize(nrecons)
                per_sample = {
                    'val_loss': ((nrecons - nsamples) ** 2).mean((1, 2)),
                    'test_reconst_mse': ((recons - samples) ** 2).mean((1, 2)),
                }
                for key, value in prefix_metrics(recons, samples, schema).items():
                    per_sample[f'val_{key}'] = value
                if so2_probe:
                    probe = []
                    for angle in SO2_PROBE_ANGLES_DEG:
                        rotated = rotate_about_z(samples, math.radians(angle), schema)
                        probe.append(((tokenizer.autoencode(rotated) - rotated) ** 2).mean((1, 2)))
                    per_sample['val_reconst_mse_so2_rot'] = torch.stack(probe).mean(0)
                for key, value in per_sample.items():
                    gathered = accelerator.gather_for_metrics(value.float().contiguous())
                    collected.setdefault(key, []).append(gathered.cpu())
                if (cfg.training.max_val_steps is not None) \
                        and batch_idx >= (cfg.training.max_val_steps - 1):
                    break
        metrics = {key: torch.cat(values).double().mean().item()
                   for key, values in collected.items()}
        # Gathered sample count: equals the validation windows when the full set
        # is evaluated (no duplicates from multi-process padding).
        metrics['val_samples'] = int(sum(len(v) for v in collected['val_loss']))
        return metrics

    def checkpoint_metadata(self):
        """Action contract mirrored into payload['metadata'] for Stage-2 checks."""
        cfg = self.cfg
        model = self.ema_model if self.ema_model is not None else self.model
        model = getattr(model, 'module', model)
        if model is None:
            return None
        dataset = {key: plain(OmegaConf.select(cfg, f'task.tokenizer.dataset.{key}', default=None))
                   for key in ('zarr_path', 'validation_zarr_path', 'val_ratio', 'seed',
                               'action_key', 'n_action_steps', 'max_train_episodes')}
        metadata = {
            'oat_action_contract_version': 1,
            'action_frame': model.action_frame,
            'action_schema': model.action_schema,
            'normalizer_symmetry': model.normalizer_symmetry,
            'action_aug': plain(OmegaConf.select(cfg, 'tokenizer.action_aug', default=None)),
            'dataset': dataset,
            'stage2': 'Stage-2 policies feed world-frame actions and accept only '
                      'action_frame=world tokenizers.',
        }
        wrist_camera = plain(OmegaConf.select(cfg, 'task.tokenizer.wrist_camera', default=None))
        if model.action_frame == 'eef_chunk_start' and wrist_camera is not None:
            metadata['wrist_camera'] = wrist_camera  # Stage-2 image-rotation rule
        return metadata



@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")), 
    config_name=pathlib.Path(__file__).stem)
def main(cfg):
    workspace = TrainOATTokWorkspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
