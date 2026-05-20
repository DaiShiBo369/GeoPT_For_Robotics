import json
import os

import numpy as np
import torch

from exp.exp_basic import Exp_Basic


class Exp_IPC(Exp_Basic):
    def __init__(self, args):
        super(Exp_IPC, self).__init__(args)
        self._visual = None
        self._visual_import_failed = False
        self.target_mean = None
        self.target_std = None
        if bool(args.normalize):
            stats = self.dataset.get_cloth_target_stats()
            self.target_mean = torch.as_tensor(stats["mean"], device=self.device, dtype=torch.float32).view(1, 1, -1)
            self.target_std = torch.as_tensor(stats["std"], device=self.device, dtype=torch.float32).view(1, 1, -1)
            print(
                "IPC target normalization enabled. "
                f"mean={stats['mean'].tolist()} std={stats['std'].tolist()} count={stats['count']}"
            )

    def _move_batch(self, batch):
        pos, fx, cond, y = batch
        return (
            pos.to(self.device, non_blocking=True),
            fx.to(self.device, non_blocking=True),
            cond.to(self.device, non_blocking=True),
            y.to(self.device, non_blocking=True),
        )

    def _forward(self, pos, fx):
        return self.model(pos, fx)

    def _decode_output(self, out: torch.Tensor) -> torch.Tensor:
        if self.target_mean is None or self.target_std is None:
            return out
        return out * self.target_std + self.target_mean

    def _encode_target(self, y: torch.Tensor) -> torch.Tensor:
        if self.target_mean is None or self.target_std is None:
            return y
        return (y - self.target_mean) / self.target_std

    def _cloth_mask(self, fx: torch.Tensor) -> torch.Tensor:
        if fx.ndim != 3 or fx.size(-1) <= 9:
            raise RuntimeError(f"IPC fx must have shape [B, N, >=10], got {tuple(fx.shape)}")
        return fx[..., 9] > 0.5

    def _require_cloth_points(self, mask: torch.Tensor) -> torch.Tensor:
        if mask.ndim != 2:
            raise RuntimeError(f"IPC cloth mask must have shape [B, N], got {tuple(mask.shape)}")

        cloth_counts = mask.sum(dim=1)
        if (cloth_counts == 0).any().item():
            missing = (cloth_counts == 0).nonzero(as_tuple=False).flatten().detach().cpu().tolist()
            raise RuntimeError(f"IPC batch samples have no cloth points at batch indices: {missing}")
        return cloth_counts

    def _cloth_relative_l2(self, out: torch.Tensor, y: torch.Tensor, fx: torch.Tensor) -> torch.Tensor:
        if out.shape != y.shape:
            raise RuntimeError(f"IPC prediction/target shape mismatch: out={tuple(out.shape)}, y={tuple(y.shape)}")

        mask = self._cloth_mask(fx)
        if out.shape[:2] != mask.shape:
            raise RuntimeError(f"IPC output/mask shape mismatch: out={tuple(out.shape)}, mask={tuple(mask.shape)}")
        self._require_cloth_points(mask)
        return self._cloth_relative_l2_with_mask(out, y, mask)

    def _cloth_relative_l2_with_mask(
        self,
        out: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        cloth_weight = mask.unsqueeze(-1).to(dtype=out.dtype)
        num_examples = out.size(0)
        diff_norms = torch.norm(((out - y) * cloth_weight).reshape(num_examples, -1), 2, 1)
        y_norms = torch.clamp(torch.norm((y * cloth_weight).reshape(num_examples, -1), 2, 1), min=1.0e-12)
        return torch.sum(diff_norms / y_norms)

    def _velocity_from_accel(self, accel: torch.Tensor, fx: torch.Tensor) -> torch.Tensor:
        if fx.ndim != 3 or fx.size(-1) < 6:
            raise RuntimeError(f"IPC fx must have shape [B, N, >=6], got {tuple(fx.shape)}")
        return fx[..., 3:6] + accel

    def _cloth_velocity_relative_l2(self, out: torch.Tensor, y: torch.Tensor, fx: torch.Tensor) -> torch.Tensor:
        if out.shape != y.shape:
            raise RuntimeError(f"IPC prediction/target shape mismatch: out={tuple(out.shape)}, y={tuple(y.shape)}")

        mask = self._cloth_mask(fx)
        if out.shape[:2] != mask.shape:
            raise RuntimeError(f"IPC output/mask shape mismatch: out={tuple(out.shape)}, mask={tuple(mask.shape)}")
        self._require_cloth_points(mask)

        pred_velocity = self._velocity_from_accel(out, fx)
        true_velocity = self._velocity_from_accel(y, fx)
        return self._cloth_relative_l2_with_mask(pred_velocity, true_velocity, mask)

    def _cloth_masked_mse(self, out: torch.Tensor, y: torch.Tensor, fx: torch.Tensor) -> torch.Tensor:
        if out.shape != y.shape:
            raise RuntimeError(f"IPC prediction/target shape mismatch: out={tuple(out.shape)}, y={tuple(y.shape)}")

        mask = self._cloth_mask(fx)
        if out.shape[:2] != mask.shape:
            raise RuntimeError(f"IPC output/mask shape mismatch: out={tuple(out.shape)}, mask={tuple(mask.shape)}")
        return self._cloth_masked_mse_with_mask(out, y, mask)

    def _cloth_masked_mse_with_mask(
        self,
        out: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        cloth_counts = self._require_cloth_points(mask).to(dtype=out.dtype)
        cloth_weight = mask.unsqueeze(-1).to(dtype=out.dtype)
        squared_error = (out - y).pow(2).mul(cloth_weight).sum(dim=(1, 2))
        return torch.mean(squared_error / (cloth_counts * out.size(-1)))

    def _training_loss(self, out: torch.Tensor, y: torch.Tensor, fx: torch.Tensor) -> torch.Tensor:
        return self._cloth_masked_mse(out, self._encode_target(y), fx)

    def vali(self):
        self.model.eval()
        accel_rel_err = 0.0
        velocity_rel_err = 0.0
        with torch.no_grad():
            for batch in self.test_loader:
                pos, fx, _, y = self._move_batch(batch)
                out = self._decode_output(self._forward(pos, fx))
                accel_rel_err += self._cloth_relative_l2(out, y, fx).item()
                velocity_rel_err += self._cloth_velocity_relative_l2(out, y, fx).item()
        total = max(len(self.test_loader.dataset), 1)
        return accel_rel_err / total, velocity_rel_err / total

    def load_pretrained_with_filter(self, model, pretrained_path, exclude_layers=None, map_location="cpu"):
        if exclude_layers is None:
            exclude_layers = ("mlp2", "ln_3")

        pretrained = torch.load(pretrained_path, map_location=map_location)
        if isinstance(pretrained, dict) and "state_dict" in pretrained:
            pretrained = pretrained["state_dict"]
        model_state = model.state_dict()

        filtered = {
            key: value
            for key, value in pretrained.items()
            if key in model_state
            and model_state[key].shape == value.shape
            and not any(excluded in key for excluded in exclude_layers)
        }
        skipped = len(pretrained) - len(filtered)
        model_state.update(filtered)
        model.load_state_dict(model_state)

        print(f"[Pretrain] Loaded {len(filtered)}/{len(pretrained)} parameters; skipped {skipped}.")
        return model

    def _build_optimizer(self):
        if self.args.optimizer == "AdamW":
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=self.args.lr,
                weight_decay=self.args.weight_decay,
            )
        if self.args.optimizer == "Adam":
            return torch.optim.Adam(
                self.model.parameters(),
                lr=self.args.lr,
                weight_decay=self.args.weight_decay,
            )
        raise ValueError("Optimizer only AdamW or Adam")

    def _build_scheduler(self, optimizer):
        if self.args.scheduler == "OneCycleLR":
            return torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=self.args.lr,
                epochs=self.args.epochs,
                steps_per_epoch=len(self.train_loader),
                pct_start=self.args.pct_start,
            )
        if self.args.scheduler == "CosineAnnealingLR":
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args.epochs)
        if self.args.scheduler == "StepLR":
            return torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=self.args.step_size,
                gamma=self.args.gamma,
            )
        raise ValueError("Scheduler must be OneCycleLR, CosineAnnealingLR, or StepLR")

    def train(self):
        if self.args.finetune:
            pretrained_path = os.path.join("./checkpoints", self.args.finetune_name + ".pt")
            self.model = self.load_pretrained_with_filter(self.model, pretrained_path)

        optimizer = self._build_optimizer()
        scheduler = self._build_scheduler(optimizer)
        train_norm_mse_list = []
        train_accel_rel_err_list = []
        train_velocity_rel_err_list = []
        val_accel_rel_err_list = []
        val_velocity_rel_err_list = []

        for ep in range(self.args.epochs):
            self.model.train()
            train_norm_mse = 0.0
            train_accel_rel_err = 0.0
            train_velocity_rel_err = 0.0

            for batch in self.train_loader:
                pos, fx, _, y = self._move_batch(batch)
                out = self._forward(pos, fx)
                loss = self._training_loss(out, y, fx)

                train_norm_mse += loss.item() * out.size(0)
                with torch.no_grad():
                    accel_out = self._decode_output(out.detach())
                    train_accel_rel_err += self._cloth_relative_l2(accel_out, y, fx).item()
                    train_velocity_rel_err += self._cloth_velocity_relative_l2(accel_out, y, fx).item()
                optimizer.zero_grad()
                loss.backward()

                if self.args.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
                optimizer.step()

                if self.args.scheduler == "OneCycleLR":
                    scheduler.step()

            if self.args.scheduler in ("CosineAnnealingLR", "StepLR"):
                scheduler.step()

            total_train = max(len(self.train_loader.dataset), 1)
            train_norm_mse /= total_train
            train_accel_rel_err /= total_train
            train_velocity_rel_err /= total_train
            print("Epoch {} Train norm_mse : {:.5f}".format(ep, train_norm_mse))
            print("Epoch {} Train accel_rel_err : {:.5f}".format(ep, train_accel_rel_err))
            print("Epoch {} Train velocity_rel_err : {:.5f}".format(ep, train_velocity_rel_err))
            train_norm_mse_list.append(train_norm_mse)
            train_accel_rel_err_list.append(train_accel_rel_err)
            train_velocity_rel_err_list.append(train_velocity_rel_err)

            val_accel_rel_err, val_velocity_rel_err = self.vali()
            print("Epoch {} Val accel_rel_err : {:.5f}".format(ep, val_accel_rel_err))
            print("Epoch {} Val velocity_rel_err : {:.5f}".format(ep, val_velocity_rel_err))
            val_accel_rel_err_list.append(val_accel_rel_err)
            val_velocity_rel_err_list.append(val_velocity_rel_err)

            if ep % 100 == 0:
                self._save_model()
            if ep % 10 == 0:
                self._save_logs(
                    train_norm_mse_list,
                    train_accel_rel_err_list,
                    train_velocity_rel_err_list,
                    val_accel_rel_err_list,
                    val_velocity_rel_err_list,
                )

        self._save_model(final=True)
        self._save_logs(
            train_norm_mse_list,
            train_accel_rel_err_list,
            train_velocity_rel_err_list,
            val_accel_rel_err_list,
            val_velocity_rel_err_list,
            final=True,
        )

    def _save_model(self, final=False):
        os.makedirs("./checkpoints", exist_ok=True)
        print("final save models" if final else "save models")
        torch.save(self.model.state_dict(), os.path.join("./checkpoints", self.args.save_name + ".pt"))

    def _save_logs(
        self,
        train_norm_mse_list,
        train_accel_rel_err_list,
        train_velocity_rel_err_list,
        val_accel_rel_err_list,
        val_velocity_rel_err_list,
        final=False,
    ):
        os.makedirs("./training_logs", exist_ok=True)
        print("final training logs" if final else "save logs")
        np.save(
            os.path.join("./training_logs", self.args.save_name + "_train_loss.npy"),
            np.array(train_norm_mse_list),
        )
        np.save(
            os.path.join("./training_logs", self.args.save_name + "_test_loss.npy"),
            np.array(val_accel_rel_err_list),
        )
        np.save(
            os.path.join("./training_logs", self.args.save_name + "_train_norm_mse.npy"),
            np.array(train_norm_mse_list),
        )
        np.save(
            os.path.join("./training_logs", self.args.save_name + "_train_relerr.npy"),
            np.array(train_accel_rel_err_list),
        )
        np.save(
            os.path.join("./training_logs", self.args.save_name + "_val_relerr.npy"),
            np.array(val_accel_rel_err_list),
        )
        np.save(
            os.path.join("./training_logs", self.args.save_name + "_train_accel_relerr.npy"),
            np.array(train_accel_rel_err_list),
        )
        np.save(
            os.path.join("./training_logs", self.args.save_name + "_train_velocity_relerr.npy"),
            np.array(train_velocity_rel_err_list),
        )
        np.save(
            os.path.join("./training_logs", self.args.save_name + "_val_accel_relerr.npy"),
            np.array(val_accel_rel_err_list),
        )
        np.save(
            os.path.join("./training_logs", self.args.save_name + "_val_velocity_relerr.npy"),
            np.array(val_velocity_rel_err_list),
        )

    def test(self):
        self._load_checkpoint()
        self._evaluate_loader(self.test_loader, "test sampled", save_outputs=False)

    def test_full_mesh(self):
        self._load_checkpoint()
        self._evaluate_loader(self.test_loader_full, "test full mesh", save_outputs=True)

    def _load_checkpoint(self):
        checkpoint_path = os.path.join("./checkpoints", self.args.save_name + ".pt")
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))

    def _evaluate_loader(self, loader, label, save_outputs=False):
        self.model.eval()
        result_dir = os.path.join("./results", self.args.save_name)
        os.makedirs(result_dir, exist_ok=True)
        output_dir = None
        frame_ids = None
        sample_offset = 0
        if save_outputs:
            output_dir = os.path.join(result_dir, "test_full_mesh_outputs")
            os.makedirs(output_dir, exist_ok=True)
            frame_ids = getattr(loader.dataset, "frame_ids", None)
            if frame_ids is None:
                raise RuntimeError("IPC full mesh output saving requires loader.dataset.frame_ids.")

        rel_err = 0.0
        velocity_rel_err = 0.0
        rel_err_split = None
        rel_err_split_max = None
        mse = 0.0
        mae = 0.0

        with torch.no_grad():
            for batch_id, batch in enumerate(loader, start=1):
                pos, fx, _, y = self._move_batch(batch)
                out = self._decode_output(self._forward(pos, fx))

                mask = self._cloth_mask(fx)
                if out.shape[:2] != mask.shape:
                    raise RuntimeError(
                        f"IPC output/mask shape mismatch: out={tuple(out.shape)}, mask={tuple(mask.shape)}"
                    )
                cloth_counts = self._require_cloth_points(mask).to(dtype=out.dtype)
                cloth_weight = mask.unsqueeze(-1).to(dtype=out.dtype)

                diff = out - y
                input_velocity = fx[..., 3:6]
                pred_velocity = input_velocity + out
                true_velocity = input_velocity + y
                rel_err += self._cloth_relative_l2_with_mask(out, y, mask).item()
                velocity_rel_err += self._cloth_relative_l2_with_mask(pred_velocity, true_velocity, mask).item()
                mse += (
                    diff.pow(2).mul(cloth_weight).sum(dim=(1, 2))
                    / (cloth_counts * out.size(-1))
                ).sum().item()
                mae += (
                    torch.abs(diff).mul(cloth_weight).sum(dim=(1, 2))
                    / (cloth_counts * out.size(-1))
                ).sum().item()

                denom = torch.clamp(torch.abs(y), min=1e-12)
                point_rel_err = torch.abs(diff) / denom
                split = (
                    point_rel_err.mul(cloth_weight).sum(dim=1)
                    / cloth_counts.unsqueeze(-1)
                ).sum(dim=0)
                split_max = point_rel_err.masked_fill(~mask.unsqueeze(-1), -float("inf")).max(dim=1)[0].sum(dim=0)
                rel_err_split = split if rel_err_split is None else rel_err_split + split
                rel_err_split_max = split_max if rel_err_split_max is None else rel_err_split_max + split_max

                if save_outputs:
                    self._save_full_mesh_outputs(
                        output_dir,
                        frame_ids,
                        sample_offset,
                        pos,
                        fx,
                        y,
                        out,
                        pred_velocity,
                        true_velocity,
                        mask,
                    )
                    sample_offset += out.size(0)

                self._maybe_visualize(pos, y, out, batch_id)

        total = max(len(loader.dataset), 1)
        rel_err /= total
        velocity_rel_err /= total
        mse /= total
        mae /= total
        if rel_err_split is None:
            rel_err_split = torch.zeros(self.args.out_dim, device=self.device)
            rel_err_split_max = torch.zeros(self.args.out_dim, device=self.device)
        else:
            rel_err_split /= total
            rel_err_split_max /= total

        print(f"{label} rel_err:{rel_err}")
        print(f"{label} mse:{mse}")
        print(f"{label} mae:{mae}")
        print(f"{label} rel_err split:{rel_err_split}")
        print(f"{label} rel_err split max:{rel_err_split_max}")
        print(f"{label} velocity rel_err:{velocity_rel_err}")

        if save_outputs:
            self._save_full_mesh_metrics(
                result_dir,
                rel_err,
                mse,
                mae,
                rel_err_split,
                rel_err_split_max,
                velocity_rel_err,
            )

    def _save_full_mesh_outputs(
        self,
        output_dir,
        frame_ids,
        sample_offset,
        pos,
        fx,
        y,
        out,
        pred_velocity,
        true_velocity,
        mask,
    ):
        batch_size = pos.size(0)
        if sample_offset + batch_size > len(frame_ids):
            raise RuntimeError(
                "IPC full mesh frame_ids shorter than evaluated batch order: "
                f"offset={sample_offset}, batch={batch_size}, frame_ids={len(frame_ids)}"
            )

        pos_np = pos.detach().cpu().numpy()
        velocity_np = fx[..., 3:6].detach().cpu().numpy()
        pred_accel_np = out.detach().cpu().numpy()
        true_accel_np = y.detach().cpu().numpy()
        pred_velocity_np = pred_velocity.detach().cpu().numpy()
        true_velocity_np = true_velocity.detach().cpu().numpy()
        mask_np = mask.detach().cpu().numpy()

        for batch_index in range(batch_size):
            frame_id = int(frame_ids[sample_offset + batch_index])
            point_indices = np.flatnonzero(mask_np[batch_index])
            np.savez_compressed(
                os.path.join(output_dir, f"frame_{frame_id}.npz"),
                frame_id=np.array(frame_id, dtype=np.int64),
                pos=pos_np[batch_index, point_indices],
                input_velocity=velocity_np[batch_index, point_indices],
                pred_accel=pred_accel_np[batch_index, point_indices],
                true_accel=true_accel_np[batch_index, point_indices],
                pred_velocity=pred_velocity_np[batch_index, point_indices],
                true_velocity=true_velocity_np[batch_index, point_indices],
                point_indices=point_indices.astype(np.int64, copy=False),
            )

    def _save_full_mesh_metrics(
        self,
        result_dir,
        rel_err,
        mse,
        mae,
        rel_err_split,
        rel_err_split_max,
        velocity_rel_err,
    ):
        metrics = {
            "acceleration": {
                "rel_err": float(rel_err),
                "mse": float(mse),
                "mae": float(mae),
                "rel_err_split": self._tensor_to_float_list(rel_err_split),
                "rel_err_split_max": self._tensor_to_float_list(rel_err_split_max),
            },
            "velocity_rel_err": float(velocity_rel_err),
        }
        with open(os.path.join(result_dir, "test_full_mesh_metrics.json"), "w", encoding="utf-8") as fp:
            json.dump(metrics, fp, indent=2)

    def _tensor_to_float_list(self, value):
        return [float(item) for item in value.detach().cpu().reshape(-1).tolist()]

    def _maybe_visualize(self, pos, y, out, batch_id):
        if self.args.vis_num <= 0 or batch_id >= self.args.vis_num:
            return
        if self._visual_import_failed:
            return
        if self._visual is None:
            try:
                from utils.visual import visual
            except ImportError as exc:
                print(f"Skipping visualization because utils.visual could not be imported: {exc}")
                self._visual_import_failed = True
                return
            self._visual = visual
        print("visual: ", batch_id)
        self._visual(pos, y, out, self.args, batch_id)
