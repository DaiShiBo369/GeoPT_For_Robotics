import os

import numpy as np
import torch

from exp.exp_basic import Exp_Basic
from utils.loss import L2Loss


class Exp_IPC(Exp_Basic):
    def __init__(self, args):
        super(Exp_IPC, self).__init__(args)
        self._visual = None
        self._visual_import_failed = False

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

    def vali(self):
        myloss = L2Loss(size_average=False)
        self.model.eval()
        rel_err = 0.0
        with torch.no_grad():
            for batch in self.test_loader:
                pos, fx, _, y = self._move_batch(batch)
                out = self._forward(pos, fx)
                rel_err += myloss(out, y).item()
        return rel_err / max(len(self.test_loader.dataset), 1)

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
        myloss = L2Loss(size_average=False)
        train_loss_list = []
        test_loss_list = []

        for ep in range(self.args.epochs):
            self.model.train()
            train_loss = 0.0

            for batch in self.train_loader:
                pos, fx, _, y = self._move_batch(batch)
                out = self._forward(pos, fx)
                loss = myloss(out, y)

                train_loss += loss.item()
                optimizer.zero_grad()
                loss.backward()

                if self.args.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
                optimizer.step()

                if self.args.scheduler == "OneCycleLR":
                    scheduler.step()

            if self.args.scheduler in ("CosineAnnealingLR", "StepLR"):
                scheduler.step()

            train_loss /= max(len(self.train_loader.dataset), 1)
            print("Epoch {} Train loss : {:.5f}".format(ep, train_loss))
            train_loss_list.append(train_loss)

            rel_err = self.vali()
            print("rel_err:{}".format(rel_err))
            test_loss_list.append(rel_err)

            if ep % 100 == 0:
                self._save_model()
            if ep % 10 == 0:
                self._save_logs(train_loss_list, test_loss_list)

        self._save_model(final=True)
        self._save_logs(train_loss_list, test_loss_list, final=True)

    def _save_model(self, final=False):
        os.makedirs("./checkpoints", exist_ok=True)
        print("final save models" if final else "save models")
        torch.save(self.model.state_dict(), os.path.join("./checkpoints", self.args.save_name + ".pt"))

    def _save_logs(self, train_loss_list, test_loss_list, final=False):
        os.makedirs("./training_logs", exist_ok=True)
        print("final training logs" if final else "save logs")
        np.save(
            os.path.join("./training_logs", self.args.save_name + "_train_loss.npy"),
            np.array(train_loss_list),
        )
        np.save(
            os.path.join("./training_logs", self.args.save_name + "_test_loss.npy"),
            np.array(test_loss_list),
        )

    def test(self):
        self._load_checkpoint()
        self._evaluate_loader(self.test_loader, "test sampled")

    def test_full_mesh(self):
        self._load_checkpoint()
        self._evaluate_loader(self.test_loader_full, "test full mesh")

    def _load_checkpoint(self):
        checkpoint_path = os.path.join("./checkpoints", self.args.save_name + ".pt")
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))

    def _evaluate_loader(self, loader, label):
        self.model.eval()
        os.makedirs(os.path.join("./results", self.args.save_name), exist_ok=True)

        rel_err = 0.0
        rel_err_split = None
        rel_err_split_max = None
        mse = 0.0
        mae = 0.0
        myloss = L2Loss(size_average=False)

        with torch.no_grad():
            for batch_id, batch in enumerate(loader, start=1):
                pos, fx, _, y = self._move_batch(batch)
                out = self._forward(pos, fx)

                rel_err += myloss(out, y).item()
                mse += (out - y).pow(2).mean(dim=1).mean(dim=1).sum().item()
                mae += torch.abs(out - y).mean(dim=1).mean(dim=1).sum().item()

                denom = torch.clamp(torch.abs(y), min=1e-12)
                split = torch.mean(torch.abs(out - y) / denom, dim=1).sum(dim=0)
                split_max = torch.max(torch.abs(out - y) / denom, dim=1)[0].sum(dim=0)
                rel_err_split = split if rel_err_split is None else rel_err_split + split
                rel_err_split_max = split_max if rel_err_split_max is None else rel_err_split_max + split_max

                self._maybe_visualize(pos, y, out, batch_id)

        total = max(len(loader.dataset), 1)
        rel_err /= total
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
