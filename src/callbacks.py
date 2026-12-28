import logging
import os
import time
from typing import Any, Dict
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint

logger = logging.getLogger(__name__)


class EpochResultPrinter(Callback):
    """Callback to print training metrics at the end of each epoch."""
    
    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Print training metrics at the end of each training epoch."""
        if trainer.global_rank != 0:
            return  # Only print on rank 0
        
        metrics = trainer.callback_metrics
        epoch = trainer.current_epoch
        
        # Extract training metrics
        train_metrics = {}
        for key in ["train_loss", "train_token_acc", "train_seq_acc", "lr"]:
            if key in metrics:
                train_metrics[key] = metrics[key].item() if hasattr(metrics[key], "item") else metrics[key]
        
        if train_metrics:
            logger.info(f"\n{'=' * 80}")
            logger.info(f"Epoch {epoch} Training Results:")
            logger.info(f"{'-' * 80}")
            for key, value in train_metrics.items():
                if "acc" in key.lower():
                    logger.info(f"  {key}: {value:.4f}")
                elif key == "lr":
                    logger.info(f"  {key}: {value:.6f}")
                else:
                    logger.info(f"  {key}: {value:.6f}")
            logger.info(f"{'=' * 80}\n")


class ValidationResultPrinter(Callback):
    """Callback to print validation metrics and examples after validation."""
    
    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Print validation metrics at the end of validation."""
        if trainer.global_rank != 0:
            return  # Only print on rank 0
        
        metrics = trainer.callback_metrics
        epoch = trainer.current_epoch
        
        # Extract validation metrics
        val_metrics = {}
        for key in metrics:
            if key.startswith("val_"):
                val_metrics[key] = metrics[key].item() if hasattr(metrics[key], "item") else metrics[key]
        
        if val_metrics:
            logger.info(f"\n{'=' * 80}")
            logger.info(f"Epoch {epoch} Validation Results:")
            logger.info(f"{'-' * 80}")
            for key, value in sorted(val_metrics.items()):
                if "acc" in key.lower():
                    logger.info(f"  {key}: {value:.4f}")
                else:
                    logger.info(f"  {key}: {value:.6f}")
            logger.info(f"{'=' * 80}\n")
        
        # ✅ 修复：安全打印验证示例（兼容新旧格式）
        if hasattr(pl_module, "validation_outputs") and pl_module.validation_outputs:
            logger.info(f"\n{'=' * 80}")
            logger.info(f"Validation Examples (Epoch {epoch}):")
            logger.info(f"{'-' * 80}")
            
            examples_printed = 0
            for example in pl_module.validation_outputs:
                if examples_printed >= 3:  # Show first 3 examples
                    break
                
                # ✅ 安全访问：兼容新旧格式
                original = example.get("original", example.get("true_smiles", "N/A"))
                predicted = example.get("predicted_original", example.get("pred_smiles", "N/A"))
                token_acc = example.get("val_token_acc", example.get("token_acc", 0.0))
                seq_acc = example.get("val_seq_acc", example.get("seq_acc", 0.0))
                
                # 只打印有有效内容的示例
                if original != "N/A" or predicted != "N/A":
                    logger.info(f"\nExample {examples_printed + 1}:")
                    logger.info(f"  Original:  {original}")
                    logger.info(f"  Generated: {predicted}")
                    logger.info(f"  Token Acc: {token_acc:.4f}")
                    logger.info(f"  Seq Acc:   {seq_acc:.4f}")
                    examples_printed += 1
            
            if examples_printed == 0:
                logger.info("  (No examples available for display)")
            
            logger.info(f"{'=' * 80}\n")
            # 注意：不要在这里清空 validation_outputs。回调的 on_validation_epoch_end 早于
            # LightningModule 的同名钩子执行，提前清空会让模型的 epoch 级聚合直接 return，
            # 从而 val_seq_acc_epoch 永远不写入、早停回调报 "metric not available"。
            # 清空动作由 NMR2SMILESModel.on_validation_epoch_end 末尾完成。


class BestModelCheckpoint(ModelCheckpoint):
    """Custom checkpoint callback with best model tracking and SwanLab integration."""
    
    def __init__(
        self,
        dirpath: str,
        monitor: str = "val_seq_acc",
        mode: str = "max",
        save_top_k: int = 3,
        filename: str = "ar-{epoch:02d}-step={step}-valacc={val_seq_acc:.4f}",
        **kwargs
    ):
        super().__init__(
            dirpath=dirpath,
            monitor=monitor,
            mode=mode,
            save_top_k=save_top_k,
            filename=filename,
            save_weights_only=False,
            every_n_epochs=5,
            save_on_train_epoch_end=False,
            enable_version_counter=False,
            # 额外保留「最近一次验证」的 last.ckpt：续训从它恢复（保证进度只增不减），
            # 最终评测仍用 val_seq_acc 最高的 top-k 模型。否则验证不涨时每次都回到旧的最优
            # ckpt 重跑同一段 epoch，永远走不出去。
            save_last=True,
            **kwargs
        )
        self.best_model_path = None
        self.best_model_score = None
    
    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Track best model and log to SwanLab."""
        super().on_validation_end(trainer, pl_module)
        
        if trainer.global_rank != 0:
            return
        
        # ✅ 修复：正确比较 best_model_score
        current_score = trainer.callback_metrics.get(self.monitor)
        if current_score is not None:
            current_score_val = current_score.item() if hasattr(current_score, "item") else current_score
            
            if self.best_model_score is None or (
                (self.mode == "max" and current_score_val > self.best_model_score) or
                (self.mode == "min" and current_score_val < self.best_model_score)
            ):
                self.best_model_score = current_score_val
                if self.best_model_path:
                    logger.info(f"\n{'=' * 80}")
                    logger.info(f"New best model saved!")
                    logger.info(f"  Path: {self.best_model_path}")
                    logger.info(f"  {self.monitor}: {self.best_model_score:.4f}")
                    logger.info(f"{'=' * 80}\n")
                
                # Log to SwanLab if available
                if hasattr(trainer, 'logger') and trainer.logger is not None:
                    try:
                        if hasattr(trainer.logger, 'experiment'):
                            trainer.logger.experiment.log({
                                "best_model_path": self.best_model_path or "N/A",
                                f"best_{self.monitor}": self.best_model_score,
                            })
                    except Exception as e:
                        logger.warning(f"Failed to log best model to SwanLab: {e}")


class EpochLastCheckpoint(Callback):
    """每个训练 epoch 结束都刷新 last.ckpt。

    BestModelCheckpoint 只在验证 epoch 写盘（save_on_train_epoch_end=False），
    撞墙续训时最多会丢掉 19 个 epoch 的进度；这里每 epoch 覆盖写一次 last.ckpt，
    续训最多只退 1 个 epoch。
    """

    def __init__(self, dirpath: str, filename: str = "last.ckpt"):
        super().__init__()
        self.dirpath = dirpath
        self.path = os.path.join(dirpath, filename)

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.global_rank != 0:
            return
        os.makedirs(self.dirpath, exist_ok=True)
        tmp = self.path + ".tmp"
        trainer.save_checkpoint(tmp)
        os.replace(tmp, self.path)


class SwanLabImageLogger(Callback):
    """Callback to log images and visualizations to SwanLab."""
    
    def __init__(self, log_every_n_epochs: int = 10):
        super().__init__()
        self.log_every_n_epochs = log_every_n_epochs
    
    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Log validation examples to SwanLab."""
        if trainer.global_rank != 0:
            return
        
        epoch = trainer.current_epoch
        
        # Only log every N epochs
        if epoch % self.log_every_n_epochs != 0:
            return
        
        # Check if SwanLab is available
        if not hasattr(trainer, 'logger') or trainer.logger is None:
            return
        
        if not hasattr(trainer.logger, 'experiment'):
            return
        
        # ✅ 修复：安全记录验证示例
        if hasattr(pl_module, "validation_outputs") and pl_module.validation_outputs:
            try:
                import swanlab
                
                examples_data = []
                for example in pl_module.validation_outputs[:5]:
                    # ✅ 安全访问键
                    original = example.get("original", example.get("true_smiles", "N/A"))
                    predicted = example.get("predicted_original", example.get("pred_smiles", "N/A"))
                    token_acc = example.get("val_token_acc", example.get("token_acc", 0.0))
                    seq_acc = example.get("val_seq_acc", example.get("seq_acc", 0.0))
                    
                    if original != "N/A" or predicted != "N/A":
                        examples_data.append({
                            "idx": len(examples_data) + 1,
                            "original": original,
                            "predicted": predicted,
                            "token_acc": f"{token_acc:.4f}",
                            "seq_acc": f"{seq_acc:.4f}",
                        })
                
                if examples_data:
                    # Log as table
                    trainer.logger.experiment.log({
                        f"validation_examples_epoch_{epoch}": swanlab.Table(
                            columns=["idx", "original", "predicted", "token_acc", "seq_acc"],
                            data=[[d["idx"], d["original"], d["predicted"], d["token_acc"], d["seq_acc"]] 
                                  for d in examples_data]
                        )
                    })
                    logger.info(f"Logged {len(examples_data)} validation examples to SwanLab")
                
            except ImportError:
                pass  # swanlab not installed
            except Exception as e:
                logger.warning(f"Failed to log examples to SwanLab: {e}")


def get_default_callbacks(config, save_dir: str):
    """Get default callbacks for training."""
    callbacks = [
        EpochResultPrinter(),
        ValidationResultPrinter(),
        GradientMonitor(log_every_n_steps=50),
        MetricCsvLogger(save_dir),
        BestModelCheckpoint(
            dirpath=save_dir,
            monitor="val_seq_acc",
            mode="max",
            save_top_k=3,
            filename="ar-{epoch:02d}-step={step}-valacc={val_seq_acc:.4f}",
        ),
        EpochLastCheckpoint(save_dir),
    ]
    
    if getattr(config, "USE_SWANLAB", False):
        callbacks.append(SwanLabImageLogger(log_every_n_epochs=10))

    patience = getattr(config, "EARLY_STOP_PATIENCE", None)
    if patience:
        # 验证每 CHECK_VAL_EVERY_N_EPOCH 个 epoch 跑一次，patience 按验证次数计。
        # 必须用 epoch 级聚合指标 val_seq_acc_epoch：val_seq_acc 每个验证 batch 都会写，
        # 取到的是最后一个 batch 的值，会让早停被 batch 级噪声提前触发。
        stopping = EarlyStopping(
            monitor="val_seq_acc_epoch", mode="max", patience=patience,
            min_delta=0.0,
        )
        init_best = getattr(config, "EARLY_STOP_INIT_BEST", None)
        if init_best is not None:
            # 续训时把早停的 best_score 对齐到已有验证历史里的最优（样本加权聚合），
            # 避免回调从续训后的首个验证点重新计数、比完整历史的 patience 规则更松。
            stopping.best_score = torch.tensor(float(init_best))
        callbacks.append(stopping)

    return callbacks


class MetricCsvLogger(Callback):
    """把每步训练 loss 和每个 epoch 的 train/val 指标落成 CSV，方便离线作图。

    每个 run 目录下产生两个文件（追加写，作业被 walltime 杀掉也不丢数据）：
      metrics_steps.csv : time,epoch,global_step,lr,train_loss
      metrics_epochs.csv: time,epoch,global_step,train_loss,train_token_acc,train_seq_acc,lr,
                          val_seq_acc,val_token_acc,val_validity,val_similarity,
                          val_seq_acc_epoch,val_validity_epoch,val_similarity_epoch
    """

    STEP_COLUMNS = ["time", "epoch", "global_step", "lr", "train_loss"]
    EPOCH_COLUMNS = [
        "time", "epoch", "global_step",
        "train_loss", "train_token_acc", "train_seq_acc", "lr",
        "val_seq_acc", "val_token_acc", "val_validity", "val_similarity",
        "val_seq_acc_epoch", "val_validity_epoch", "val_similarity_epoch",
    ]

    def __init__(self, out_dir: str):
        super().__init__()
        self.out_dir = out_dir
        self.steps_path = os.path.join(out_dir, "metrics_steps.csv")
        self.epochs_path = os.path.join(out_dir, "metrics_epochs.csv")

    @staticmethod
    def _prepare(path: str, columns) -> None:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(",".join(columns) + "\n")

    @staticmethod
    def _append(path: str, row) -> None:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(",".join(row) + "\n")

    @staticmethod
    def _scalar(value) -> str:
        if value is None:
            return ""
        if hasattr(value, "item"):
            value = value.item()
        try:
            return f"{float(value):.6f}"
        except (TypeError, ValueError):
            return ""

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.global_rank != 0:
            return
        self._prepare(self.steps_path, self.STEP_COLUMNS)
        self._prepare(self.epochs_path, self.EPOCH_COLUMNS)

    def on_train_batch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule,
        outputs, batch, batch_idx: int,
    ) -> None:
        if trainer.global_rank != 0:
            return
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        if loss is None:
            return
        lr = ""
        try:
            lr = self._scalar(trainer.optimizers[0].param_groups[0].get("lr"))
        except (IndexError, AttributeError):
            pass
        row = [
            f"{time.time():.3f}",
            str(trainer.current_epoch),
            str(trainer.global_step),
            lr,
            self._scalar(loss.detach() if hasattr(loss, "detach") else loss),
        ]
        self._append(self.steps_path, row)

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.global_rank != 0:
            return
        metrics = trainer.callback_metrics
        row = [
            f"{time.time():.3f}",
            str(trainer.current_epoch),
            str(trainer.global_step),
        ]
        for key in self.EPOCH_COLUMNS[3:]:
            row.append(self._scalar(metrics.get(key)))
        self._append(self.epochs_path, row)



class GradientMonitor(Callback):
    """Monitor gradients and detect NaN/Inf issues."""
    
    def __init__(self, log_every_n_steps: int = 50):
        super().__init__()
        self.log_every_n_steps = log_every_n_steps
    
    def on_after_backward(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Check gradients after backward pass."""
        if trainer.global_step % self.log_every_n_steps != 0:
            return
        if trainer.global_rank != 0:
            return
        
        has_nan = False
        has_inf = False
        max_grad = 0.0
        
        for name, param in pl_module.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any():
                    has_nan = True
                    logger.warning(f"NaN gradient detected in {name}")
                if torch.isinf(param.grad).any():
                    has_inf = True
                    logger.warning(f"Inf gradient detected in {name}")
                grad_norm = param.grad.norm().item()
                max_grad = max(max_grad, grad_norm)
        
        if has_nan or has_inf:
            logger.error(f"Gradient issues at step {trainer.global_step}: NaN={has_nan}, Inf={has_inf}")
        
        if trainer.logger:
            trainer.logger.log_metrics({
                "grad_max_norm": max_grad,
                "grad_has_nan": float(has_nan),
                "grad_has_inf": float(has_inf),
            }, step=trainer.global_step)


__all__ = [
    "EpochResultPrinter",
    "ValidationResultPrinter", 
    "BestModelCheckpoint",
    "SwanLabImageLogger",
    "GradientMonitor",
    "MetricCsvLogger",
    "get_default_callbacks",
]
