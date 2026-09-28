# Copyright 2026 WALA authors. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");

"""
WALA’s trainer is built directly on native PyTorch + Accelerate + DeepSpeed, keeping the loop explicit and easy to hack.
Conventions:
1. Store runtime state in dicts where possible (simplifies data info, procesing info, config, etc).
2. Use multiple dataloaders to adapt heterogeneous data types / task mixtures.
3. Put each training strategy in its own `trainer_*.py` file (avoid large if‑else chains).
"""

# Standard Library
import argparse
import gc
import json
import os
import time
from pathlib import Path
from datetime import timedelta
from typing import Tuple

# Third-Party Libraries
import numpy as np
import torch
import torch.distributed as dist
import wandb
from accelerate import Accelerator, DeepSpeedPlugin, InitProcessGroupKwargs
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor, get_scheduler

# Local Modules
from wala.dataloader import build_dataloader
from wala.model.framework.base_framework import build_framework
from wala.training.trainer_utils.config_tracker import AccessTrackedConfig, wrap_config
from wala.training.trainer_utils.trainer_tools import TrainerUtils, build_param_lr_groups, normalize_dotlist_args

deepspeed_plugin = DeepSpeedPlugin()
# Avoid default c10d 30-minute timeout (1800000ms) on slow/imbalanced steps.
# You can override via env: TORCH_DIST_TIMEOUT_MINUTES=1440
dist_timeout_minutes = int(os.environ.get("TORCH_DIST_TIMEOUT_MINUTES", "1440"))
process_group_kwargs = InitProcessGroupKwargs(timeout=timedelta(minutes=dist_timeout_minutes))
accelerator = Accelerator(deepspeed_plugin=deepspeed_plugin, kwargs_handlers=[process_group_kwargs])
accelerator.print(accelerator.state)

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Initialize logger
logger = get_logger(__name__)


def load_fast_tokenizer():
    return AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)


def setup_directories(cfg) -> Path:
    """Create output directory and checkpoint directory."""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)

        # Save full config (all parameters) immediately
        if isinstance(cfg, AccessTrackedConfig):
            cfg.save_full_config(output_dir / "config.full.yaml")
            logger.info(f"📋 Full configuration saved to {output_dir / 'config.full.yaml'}")

    return output_dir


def prepare_data(cfg, accelerator, output_dir) -> DataLoader:
    """Prepare VLA training data."""
    logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)

    accelerator.dataloader_config.dispatch_batches = False
    return vla_train_dataloader


def setup_optimizer_and_scheduler(model, cfg) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """Set optimizer and scheduler."""
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
    )

    for i, group in enumerate(param_groups):
        n_params = sum(p.numel() for p in group["params"])
        n_tensors = len(group["params"])
        lr = group.get("lr", None)
        name = group.get("name", f"group_{i}")
        print(f"[OPT GROUP] {i}: name={name}, lr={lr}, tensors={n_tensors}, params={n_params}")

    if dist.is_initialized() and dist.get_rank() == 0:
        for group in optimizer.param_groups:
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, num_params={len(group['params'])}")

    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.trainer.num_warmup_steps,
        num_training_steps=cfg.trainer.max_train_steps,
        scheduler_specific_kwargs=cfg.trainer.scheduler_specific_kwargs,
    )

    return optimizer, lr_scheduler


class VLATrainer(TrainerUtils):
    def __init__(self, cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator

        self.completed_steps = 0
        self.total_batch_size = self._calculate_total_batch_size()

    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        self._init_checkpointing()
        self._adjust_lr_scheduler_for_resume()

        freeze_modules = (
            self.config.trainer.freeze_modules
            if (self.config and hasattr(self.config.trainer, "freeze_modules"))
            else None
        )
        self.model = self.freeze_backbones(self.model, freeze_modules=freeze_modules)
        self.print_trainable_parameters(self.model)

        self.model, self.optimizer, self.vla_train_dataloader = self.setup_distributed_training(
            self.accelerator,
            self.model,
            self.optimizer,
            self.vla_train_dataloader,
        )

        self._init_wandb()

    def _calculate_total_batch_size(self):
        """Calculate global batch size."""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.accelerator.gradient_accumulation_steps
        )

    def _init_wandb(self):
        """Initialize Weights & Biases."""
        if self.accelerator.is_main_process:
            wandb.init(
                name=self.config.run_id,
                dir=os.path.join(self.config.output_dir, "wandb"),
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                group="vla-train",
            )

    def _init_checkpointing(self):
        """Initialize checkpoint directory and handle checkpoint loading."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)
        self.resume_from_checkpoint = pretrained_checkpoint

        if is_resume:
            resume_from_checkpoint, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            if resume_from_checkpoint:
                self.resume_from_checkpoint = resume_from_checkpoint
                self.model = self.load_pretrained_backbones(self.model, self.resume_from_checkpoint, reload_modules=None)
                logger.info(
                    f"Resuming training from checkpoint: {self.resume_from_checkpoint}, steps: {self.completed_steps}"
                )
                return

            logger.warning(f"No valid checkpoint found in {self.checkpoint_dir}. Starting training from scratch.")
            self.completed_steps = 0

        if pretrained_checkpoint:
            reload_modules = getattr(self.config.trainer, "reload_modules", None)
            self.model = self.load_pretrained_backbones(self.model, pretrained_checkpoint, reload_modules=reload_modules)
            self.completed_steps = 0
            self.resume_from_checkpoint = pretrained_checkpoint
            logger.info(f"Loaded pretrained checkpoint: {pretrained_checkpoint}, steps: {self.completed_steps}")
        else:
            logger.info("No pretrained checkpoint provided. Starting training from scratch.")
            self.completed_steps = 0

    def _adjust_lr_scheduler_for_resume(self):
        """Adjust LR scheduler state after resuming from non-zero steps."""
        if self.completed_steps > 0:
            logger.info(f"Adjusting LR scheduler for resume from step {self.completed_steps}")
            for _ in range(self.completed_steps):
                self.lr_scheduler.step()
            logger.info(
                f"LR scheduler adjusted to step {self.completed_steps}, current LR: {self.lr_scheduler.get_last_lr()}"
            )

    def _load_checkpoint(self, checkpoint_path):
        """Load checkpoint."""
        self.accelerator.load_state(checkpoint_path)
        self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

    def _save_checkpoint(self):
        """Save current training state."""
        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            checkpoint_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")

            state_dict = self.accelerator.get_state_dict(self.model)
            if save_format == "safetensors":
                from safetensors.torch import save_file

                save_file(state_dict, checkpoint_path + "_model.safetensors")
            elif save_format == "pt":
                torch.save(state_dict, checkpoint_path + "_pytorch_model.pt")
            else:
                raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")

            summary_data = {"steps": self.completed_steps}
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")

            if isinstance(self.config, AccessTrackedConfig):
                logger.info("📊 Saving accessed configuration...")
                output_dir = Path(self.config.output_dir)
                self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
                full_cfg_path = output_dir / "config.full.yaml"
                logger.info(f"📦 Saving full merged configuration to `{full_cfg_path}`...")
                self.config.save_full_config(full_cfg_path)
                logger.info("✅ Configuration files saved")

        self.accelerator.wait_for_everyone()

    def _log_metrics(self, metrics):
        """Record training metrics."""
        if self.completed_steps % self.config.trainer.logging_frequency == 0 and dist.get_rank() == 0:
            metrics["learning_rate"] = self.lr_scheduler.get_last_lr()[0]
            metrics["epoch"] = round(self.completed_steps / len(self.vla_train_dataloader), 2)
            wandb.log(metrics, step=self.completed_steps)
            logger.info(f"Step {self.completed_steps}, Info: {metrics})")

    def _create_data_iterators(self):
        """Create data iterators."""
        self.vla_iter = self._new_data_iterator()
        self._last_worker_restart_step = self.completed_steps

    def _new_data_iterator(self):
        num_workers = int(getattr(self.vla_train_dataloader, "num_workers", 0) or 0)
        start_method = torch.multiprocessing.get_start_method(allow_none=True)
        # Keep the large dataset metadata graph shared across forked workers.
        if (
            num_workers > 0
            and os.name == "posix"
            and start_method in {None, "fork"}
            and hasattr(gc, "freeze")
            and not getattr(self, "_dataloader_gc_frozen", False)
        ):
            gc.collect()
            gc.freeze()
            self._dataloader_gc_frozen = True
        return iter(self.vla_train_dataloader)

    def _recycle_data_workers_if_needed(self):
        interval = int(
            self.config.datasets.vla_data.get("worker_restart_interval_steps", 0) or 0
        )
        num_workers = int(getattr(self.vla_train_dataloader, "num_workers", 0) or 0)
        if interval <= 0 or num_workers <= 0:
            return

        last_restart = getattr(self, "_last_worker_restart_step", self.completed_steps)
        if self.completed_steps - last_restart < interval:
            return

        iterator = self.vla_iter
        close = getattr(iterator, "close", None)
        if callable(close):
            close()
        end = getattr(self.vla_train_dataloader, "end", None)
        if callable(end):
            end()
        self.vla_iter = None
        del iterator
        gc.collect()

        current_epoch = int(getattr(self.vla_train_dataloader, "iteration", 0))
        next_epoch = current_epoch + 1
        set_epoch = getattr(self.vla_train_dataloader, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(next_epoch)
        dataset = getattr(self.vla_train_dataloader, "dataset", None)
        dataset_set_epoch = getattr(dataset, "set_epoch", None)
        if callable(dataset_set_epoch):
            dataset_set_epoch(next_epoch)

        self.vla_iter = self._new_data_iterator()
        self._last_worker_restart_step = self.completed_steps
        if self.accelerator.is_local_main_process:
            logger.info(
                f"Recreated DataLoader workers at step {self.completed_steps} "
                f"(data epoch {next_epoch})."
            )

    def _get_next_batch(self):
        """Get next batch (automatically handle data loop)."""
        self._recycle_data_workers_if_needed()
        try:
            batch_vla = next(self.vla_iter)
        except StopIteration:
            if not hasattr(self, "vla_epoch_count"):
                self.vla_epoch_count = 0
            self.vla_iter, self.vla_epoch_count = TrainerUtils._reset_dataloader(
                self.vla_train_dataloader, self.vla_epoch_count
            )
            batch_vla = next(self.vla_iter)

        return batch_vla

    def _save_config_snapshot(self):
        """Save accessed config snapshot. Called at train start and each checkpoint."""
        if self.accelerator.is_main_process and isinstance(self.config, AccessTrackedConfig):
            output_dir = Path(self.config.output_dir)
            self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
            logger.info(f"📊 Accessed config snapshot saved to {output_dir / 'config.yaml'}")

    def train(self):
        """Execute training loop."""
        self._log_training_config()
        self._save_config_snapshot()
        self._create_data_iterators()
        progress_bar = tqdm(
            range(self.config.trainer.max_train_steps), disable=not self.accelerator.is_local_main_process
        )

        while self.completed_steps < self.config.trainer.max_train_steps:
            t_start_data = time.perf_counter()
            batch_vla = self._get_next_batch()
            t_end_data = time.perf_counter()

            t_start_model = time.perf_counter()
            step_metrics = self._train_step(batch_vla)
            t_end_model = time.perf_counter()

            if self.accelerator.sync_gradients:
                progress_bar.update(1)
                self.completed_steps += 1

            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix(
                    {
                        "data_times": f"{t_end_data - t_start_data:.3f}",
                        "model_times": f"{t_end_model - t_start_model:.3f}",
                    }
                )

            if self.completed_steps % self.config.trainer.eval_interval == 0:
                step_metrics = self.eval_action_model(step_metrics)

            step_metrics["data_time"] = t_end_data - t_start_data
            step_metrics["model_time"] = t_end_model - t_start_model
            self._log_metrics(step_metrics)

            if self.completed_steps % self.config.trainer.save_interval == 0 and self.completed_steps > 0:
                self._save_checkpoint()

            if self.completed_steps >= self.config.trainer.max_train_steps:
                break

        self._finalize_training()

    def eval_action_model(self, step_metrics: dict = None) -> dict:
        """Run simple action-eval on current batch and attach score to metrics."""
        if step_metrics is None:
            step_metrics = {}

        examples = self._get_next_batch()
        
        valid_actions = [example.get("action") for example in examples if example.get("action") is not None]
        
        output_dict = self.model.predict_action(examples=examples, use_ddim=True, num_ddim_steps=20)

        if self.accelerator.is_main_process:
            normalized_actions = output_dict["normalized_actions"]
            
            if len(valid_actions) == 0 or len(normalized_actions) == 0:
                step_metrics["mse_score"] = 0.0 
            else:
                actions_arr = np.array(valid_actions)[:, -normalized_actions.shape[-2]:, :]  # (B_valid, chunk_len, action_dim)
                num_pots = np.prod(actions_arr.shape)
                
                assert normalized_actions.shape == actions_arr.shape, \
                    f"Eval alignment error! Pred shape: {normalized_actions.shape}, GT shape: {actions_arr.shape}"
                
                score = TrainerUtils.euclidean_distance(normalized_actions, actions_arr)
                step_metrics["mse_score"] = score / num_pots

        del examples
        dist.barrier()
        return step_metrics

    def _log_training_config(self):
        """Record training config."""
        if self.accelerator.is_main_process:
            logger.info("***** Training Configuration *****")
            logger.info(f"  Total optimization steps = {self.config.trainer.max_train_steps}")
            logger.info(f"  Per device batch size = {self.config.datasets.vla_data.per_device_batch_size}")
            logger.info(f"  Gradient accumulation steps = {self.config.trainer.gradient_accumulation_steps}")
            logger.info(f"  Total batch size = {self.total_batch_size}")

    def _should_profile_model_time(self) -> bool:
        if not bool(getattr(self.config.trainer, "profile_model_time", False)):
            return False
        frequency = int(getattr(self.config.trainer, "profile_model_time_frequency", 50))
        next_completed_step = self.completed_steps + 1
        return frequency > 0 and next_completed_step % frequency == 0

    def _profile_cuda_sync_enabled(self, enabled: bool) -> bool:
        return enabled and bool(getattr(self.config.trainer, "profile_model_time_cuda_sync", True))

    def _profile_sync(self, enabled: bool) -> None:
        if enabled and torch.cuda.is_available():
            torch.cuda.synchronize()

    def _profile_time(self, enabled: bool) -> float:
        self._profile_sync(enabled)
        return time.perf_counter()

    def _profile_reduce(self, value: float) -> float:
        reduce_mode = str(getattr(self.config.trainer, "profile_model_time_reduce", "max")).lower()
        if reduce_mode in {"none", "rank0", "local"} or not dist.is_initialized():
            return float(value)

        tensor = torch.tensor(float(value), device=self.accelerator.device)
        if reduce_mode in {"mean", "avg"}:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            tensor /= dist.get_world_size()
        elif reduce_mode == "min":
            dist.all_reduce(tensor, op=dist.ReduceOp.MIN)
        else:
            dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
        return float(tensor.item())

    def _metric_to_float(self, key, value):
        if torch.is_tensor(value):
            value = value.detach()
            if key.startswith("profile/"):
                return self._profile_reduce(float(value.float().item()))
            return value.item()
        if isinstance(value, (int, float)):
            if key.startswith("profile/"):
                return self._profile_reduce(float(value))
            return value
        return value

    def _train_step(self, batch_vla, batch_vlm=None):
        """Execute single training step."""
        profile_enabled = self._should_profile_model_time()
        profile_cuda_sync = self._profile_cuda_sync_enabled(profile_enabled)
        profile_metrics = {
            "profile/train_zero_grad": 0.0,
            "profile/train_forward": 0.0,
            "profile/train_backward": 0.0,
            "profile/train_grad_clip": 0.0,
            "profile/train_optimizer_step": 0.0,
            "profile/train_scheduler": 0.0,
        } if profile_enabled else {}

        def record_profile(name, start_time):
            if not profile_enabled:
                return
            end_time = self._profile_time(profile_cuda_sync)
            profile_metrics[f"profile/{name}"] = end_time - start_time

        with self.accelerator.accumulate(self.model):
            t_part = self._profile_time(profile_cuda_sync)
            self.optimizer.zero_grad()
            record_profile("train_zero_grad", t_part)

            t_part = self._profile_time(profile_cuda_sync)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output_dict = self.model.forward(
                    batch_vla,
                    profile_model_time=profile_enabled,
                    profile_model_time_cuda_sync=profile_cuda_sync,
                )
                if "total_loss" in output_dict:
                    total_loss = output_dict["total_loss"]
                else:
                    total_loss = output_dict["action_loss"]
            record_profile("train_forward", t_part)

            t_part = self._profile_time(profile_cuda_sync)
            self.accelerator.backward(total_loss)
            record_profile("train_backward", t_part)

            if self.config.trainer.gradient_clipping is not None:
                t_part = self._profile_time(profile_cuda_sync)
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)
                record_profile("train_grad_clip", t_part)

            t_part = self._profile_time(profile_cuda_sync)
            self.optimizer.step()
            record_profile("train_optimizer_step", t_part)

            # Keep the learning-rate schedule aligned with real optimizer updates.
            if self.accelerator.sync_gradients:
                t_part = self._profile_time(profile_cuda_sync)
                self.lr_scheduler.step()

                unwrapped_model = self.accelerator.unwrap_model(self.model)
                if hasattr(unwrapped_model, "update_ema_targets"):
                    unwrapped_model.update_ema_targets(momentum=0.996)
                record_profile("train_scheduler", t_part)

        metrics = {k: self._metric_to_float(k, v) for k, v in output_dict.items()}
        for key, value in profile_metrics.items():
            metrics[key] = self._profile_reduce(value)
        return metrics

    def _finalize_training(self):
        """Training end processing."""
        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            final_checkpoint = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_checkpoint, exist_ok=True)
            state_dict = self.accelerator.get_state_dict(self.model)
            if save_format == "safetensors":
                from safetensors.torch import save_file

                save_file(state_dict, os.path.join(final_checkpoint, "model.safetensors"))
            elif save_format == "pt":
                torch.save(state_dict, os.path.join(final_checkpoint, "pytorch_model.pt"))
            else:
                raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")
            logger.info(f"Training complete. Final model saved at {final_checkpoint}")

        if self.accelerator.is_main_process:
            wandb.finish()

        self.accelerator.wait_for_everyone()


def main(cfg) -> None:
    logger.info("VLA Training :: Warming Up")

    cfg = wrap_config(cfg)
    logger.info("✅ Configuration wrapped for access tracking")

    output_dir = setup_directories(cfg=cfg)
    vla = build_framework(cfg)
    vla_train_dataloader = prepare_data(cfg=cfg, accelerator=accelerator, output_dir=output_dir)
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)

    trainer = VLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    trainer.prepare_training()
    trainer.train()

    logger.info("... and that's all, folks!")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="wala/config/training/wala_cotrain_oxe.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)
    dotlist = normalize_dotlist_args(clipargs)
    cli_cfg = OmegaConf.from_dotlist(dotlist)
    cfg = OmegaConf.merge(cfg, cli_cfg)

    cfg = wrap_config(cfg, cli_overrides=dotlist)

    main(cfg)
