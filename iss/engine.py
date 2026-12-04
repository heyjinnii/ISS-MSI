import math
import os
import time

import h5py
import numpy as np
import pandas as pd
import torch

from .losses import compute_loss
from .scheduler import CosineAnnealingWarmupRestarts


def build_optimizer(cfg, model):
    s = cfg['train']['scheduler']
    # The scheduler overwrites the learning rate (it starts at min_lr and warms up to max_lr).
    optimizer = torch.optim.AdamW(model.parameters(), lr=s['min_lr'], eps=1e-6, weight_decay=0.0)
    scheduler = CosineAnnealingWarmupRestarts(
        optimizer, first_cycle_steps=s['cycle_steps'], cycle_mult=1.0, max_lr=s['max_lr'],
        min_lr=s['min_lr'], warmup_steps=s['warmup_steps'], gamma=s['gamma'])
    return optimizer, scheduler


class Trainer:
    """Epoch loop: scheduler step -> train -> validation; keeps the checkpoint with the lowest
    validation loss (AE + recon). The test set is never used during training."""

    def __init__(self, cfg, model, train_loader, val_loader, device, out_dir, logger):
        self.cfg = cfg
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.out_dir = out_dir
        self.logger = logger
        t = cfg['train']
        self.epochs = t['epochs']
        self.accum = t.get('grad_accum', 1)
        self.clip = t.get('clip_grad_norm', 1.0)
        self.save_every = t.get('save_every', 5)
        self.loss_w = cfg['loss']
        self.optimizer, self.scheduler = build_optimizer(cfg, model)
        self.start_epoch = 1
        self.best_val = math.inf

    # ------------------------------------------------------------- checkpoint
    def _state(self, epoch):
        return {'epoch': epoch, 'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
                'scheduler': self.scheduler.state_dict(), 'best_val': self.best_val, 'config': self.cfg}

    def resume(self, path):
        ckpt = torch.load(path, map_location='cpu')
        self.model.load_state_dict(ckpt['model'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.scheduler.load_state_dict(ckpt['scheduler'])
        self.best_val = ckpt.get('best_val', math.inf)
        self.start_epoch = ckpt['epoch'] + 1
        self.logger.info('resumed from %s (next epoch %d)', path, self.start_epoch)

    # ------------------------------------------------------------------ loops
    def train_epoch(self, epoch):
        self.scheduler.step()
        self.model.train()
        self.optimizer.zero_grad()
        losses, aes = [], []
        for i, batch in enumerate(self.train_loader):
            x = batch['image'].to(self.device)
            gt = batch['illum'].to(self.device)
            out = self.model(x)
            loss, ae, _ = compute_loss(out, x, gt, self.loss_w)
            loss = torch.nan_to_num(loss / self.accum)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.clip)
            if (i + 1) % self.accum == 0:
                self.optimizer.step()
                self.optimizer.zero_grad()
            losses.append(loss.item())
            aes.append(ae.mean().item())
        return float(np.mean(losses)), float(np.mean(aes))

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        losses, aes = [], []
        for batch in self.val_loader:
            x = batch['image'].to(self.device)
            gt = batch['illum'].to(self.device)
            loss, ae, _ = compute_loss(self.model(x), x, gt, self.loss_w)
            losses.append(loss.item())
            aes.extend(ae.cpu().tolist())
        return float(np.mean(losses)), float(np.mean(aes))

    def fit(self):
        for epoch in range(self.start_epoch, self.epochs + 1):
            t0 = time.time()
            train_loss, train_ae = self.train_epoch(epoch)
            val_loss, val_ae = self.evaluate()
            lr = self.optimizer.param_groups[0]['lr']
            msg = 'epoch %d/%d  lr %.3e  train loss %.4f AE %.3f | val loss %.4f AE %.3f  (%.0fs)' % (
                epoch, self.epochs, lr, train_loss, train_ae, val_loss, val_ae, time.time() - t0)
            if val_loss < self.best_val:
                self.best_val = val_loss
                torch.save(self._state(epoch), os.path.join(self.out_dir, 'best.pt'))
                msg += '  * best'
            self.logger.info(msg)
            if epoch % self.save_every == 0 or epoch == self.epochs:
                torch.save(self._state(epoch), os.path.join(self.out_dir, 'last.pt'))


@torch.no_grad()
def run_test(model, loader, device, save_h5=None):
    """Evaluate a model; returns a DataFrame with per-image angular errors (degrees).

    If ``save_h5`` is given, per-image outputs are written for visualisation
    (input image, GT/estimated illuminant, reconstructed reflectance, GT reflectance if available).
    """
    from .losses import angular_error

    model.eval()
    names, aes = [], []
    h5 = h5py.File(save_h5, 'w') if save_h5 else None
    for batch in loader:
        x = batch['image'].to(device)
        gt = batch['illum'].to(device)
        out = model(x)
        est = out['illum'] / out['illum'].max(dim=1, keepdim=True)[0]
        ae = angular_error(est, gt)
        names.extend(batch['name'])
        aes.extend(ae.cpu().tolist())
        if h5 is not None:
            for i, n in enumerate(batch['name']):
                g = h5.create_group(n)
                g.create_dataset('image', data=x[i].cpu().numpy())
                g.create_dataset('gt_illum', data=gt[i].cpu().numpy())
                g.create_dataset('est_illum', data=est[i].cpu().numpy())
                g.create_dataset('recon_reflectance', data=out['reflectance'][i].cpu().numpy())
                g.create_dataset('recon_image', data=out['recon'][i].cpu().numpy())
                if 'reflectance' in batch:
                    g.create_dataset('gt_reflectance', data=batch['reflectance'][i].numpy())
    if h5 is not None:
        h5.close()
    return pd.DataFrame({'name': names, 'AE': aes})
