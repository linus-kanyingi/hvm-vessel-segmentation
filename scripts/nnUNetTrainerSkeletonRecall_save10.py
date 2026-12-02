"""Skeleton Recall loss trainer for this nnU-Net fork (v2.6.2 code base), one self-contained file.

Adapted from MIC-DKFZ/Skeleton-Recall (Apache License 2.0):
Kirchhoff et al., "Skeleton Recall Loss for Connectivity Conserving and Resource Efficient
Segmentation of Thin Tubular Structures", ECCV 2024. https://github.com/MIC-DKFZ/Skeleton-Recall
Changes: everything in one file (the plugin needs nnunetv2>=2.8 and nnUNet_extTrainer, which this
fork lacks), and checkpoints every 10 epochs like nnUNetTrainer_save10.

Loss = Dice + cross-entropy + weight_srec * soft recall of the prediction on a "tubed" skeleton
(centreline dilated by 2 voxels) of the ground truth. The skeleton is computed during data loading.
"""
import warnings
from typing import Callable, List, Union

import numpy as np
import torch
from torch import nn
from scipy import ndimage as ndi
from skimage.morphology import skeletonize, dilation

from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform, SegOnlyTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.ddp_allgather import AllGatherGrad
from nnunetv2.utilities.helpers import softmax_helper_dim1


# ---------------------------------------------------------------- data loading: tubed skeleton
class SkeletonTransform(SegOnlyTransform):
    """Appends the (2-voxel tubed) skeleton of the segmentation as an extra target channel."""

    def __init__(self, do_tube: bool = True):
        super().__init__()
        self.do_tube = do_tube

    @staticmethod
    def get_tube_footprint(ndim: int) -> np.ndarray:
        return ndi.iterate_structure(ndi.generate_binary_structure(ndim, 1), 2)

    def _apply_to_segmentation(self, segmentation: Union[torch.Tensor, List[torch.Tensor]], **params):
        if isinstance(segmentation, list):
            return [self._add_skeleton(segmentation[0])] + segmentation[1:]
        return self._add_skeleton(segmentation)

    def _add_skeleton(self, segmentation: torch.Tensor) -> torch.Tensor:
        seg = segmentation[0].numpy()
        bin_seg = seg > 0
        seg_skel = np.zeros_like(seg, dtype=np.int16)
        if np.any(bin_seg):
            skel = (skeletonize(bin_seg) > 0).astype(np.int16)
            if self.do_tube:
                skel = dilation(skel, footprint=self.get_tube_footprint(skel.ndim))
            seg_skel = skel * seg.astype(np.int16)        # keep the class (hepatic / portal) on the skeleton
        return torch.cat((segmentation, torch.from_numpy(seg_skel)[None].to(segmentation.dtype)))


def add_skeleton_transform(transforms: BasicTransform, skeleton_deep_supervision: bool,
                           do_tube: bool = True) -> BasicTransform:
    assert isinstance(transforms, ComposeTransforms)
    ds_idx = next((i for i, t in enumerate(transforms.transforms) if isinstance(t, DownsampleSegForDSTransform)),
                  None)
    idx = len(transforms.transforms) if ds_idx is None else (ds_idx if skeleton_deep_supervision else ds_idx + 1)
    transforms.transforms.insert(idx, SkeletonTransform(do_tube=do_tube))
    return transforms


def strip_skeleton(target):
    if isinstance(target, list):
        return [i[:, :1] for i in target]
    return target[:, :1]


# ---------------------------------------------------------------- loss
class SoftSkeletonRecallLoss(nn.Module):
    def __init__(self, apply_nonlin: Callable = None, batch_dice: bool = False, do_bg: bool = True,
                 smooth: float = 1., ddp: bool = True):
        super().__init__()
        if do_bg:
            raise RuntimeError("skeleton recall does not work with background")
        self.batch_dice, self.apply_nonlin, self.smooth, self.ddp = batch_dice, apply_nonlin, smooth, ddp

    def forward(self, x, y, loss_mask=None):
        shp_x, shp_y = x.shape, y.shape
        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)
        x = x[:, 1:]
        axes = list(range(2, len(shp_x)))
        with torch.no_grad():
            if len(shp_x) != len(shp_y):
                y = y.view((shp_y[0], 1, *shp_y[1:]))
            if all(i == j for i, j in zip(shp_x, shp_y)):
                y_onehot = y[:, 1:]
            else:
                y_onehot = torch.zeros(shp_x, device=x.device, dtype=y.dtype)
                y_onehot.scatter_(1, y.long(), 1)
                y_onehot = y_onehot[:, 1:]
            sum_gt = y_onehot.sum(axes) if loss_mask is None else (y_onehot * loss_mask).sum(axes)
        inter_rec = (x * y_onehot).sum(axes) if loss_mask is None else (x * y_onehot * loss_mask).sum(axes)
        if self.ddp and self.batch_dice:
            inter_rec = AllGatherGrad.apply(inter_rec).sum(0)
            sum_gt = AllGatherGrad.apply(sum_gt).sum(0)
        if self.batch_dice:
            inter_rec, sum_gt = inter_rec.sum(0), sum_gt.sum(0)
        rec = (inter_rec + self.smooth) / torch.clip(sum_gt + self.smooth, 1e-8)
        return -rec.mean()


class DC_SkelREC_and_CE_loss(nn.Module):
    def __init__(self, soft_dice_kwargs, soft_skelrec_kwargs, ce_kwargs, weight_ce=1, weight_dice=1,
                 weight_srec=1, ignore_label=None, dice_class=MemoryEfficientSoftDiceLoss):
        super().__init__()
        self.weight_srec, self.ignore_label = weight_srec, ignore_label
        self.dc_and_ce = DC_and_CE_loss(soft_dice_kwargs, ce_kwargs, weight_ce=weight_ce, weight_dice=weight_dice,
                                        ignore_label=ignore_label, dice_class=dice_class)
        self.srec = SoftSkeletonRecallLoss(apply_nonlin=softmax_helper_dim1, **soft_skelrec_kwargs)

    def forward(self, net_output: torch.Tensor, target: torch.Tensor):
        """target: (b, 2, ...) = segmentation + skeleton; (b, 1, ...) at lower deep-supervision scales."""
        target_seg, target_skel = target[:, :1], target[:, 1:]
        result = self.dc_and_ce(net_output, target_seg)
        if self.weight_srec != 0 and target.shape[1] == 2:
            mask = None
            if self.ignore_label is not None:
                mask = target_seg != self.ignore_label
                target_skel = torch.where(mask, target_skel, 0)
            result = result + self.weight_srec * self.srec(net_output, target_skel, loss_mask=mask)
        return result


# ---------------------------------------------------------------- trainer
class nnUNetTrainerSkeletonRecall_save10(nnUNetTrainer):
    skeleton_deep_supervision = False

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.weight_srec = 1          # authors' default weight for the skeleton recall term
        self.save_every = 10          # checkpoint every 10 epochs (2-day job limit)
        if self.label_manager.has_regions:
            raise NotImplementedError("trainer not implemented for regions")

    def _build_loss(self):
        if self.label_manager.ignore_label is not None:
            warnings.warn('Skeleton Recall with an ignore label is experimental')
        loss = DC_SkelREC_and_CE_loss(
            soft_dice_kwargs={'batch_dice': self.configuration_manager.batch_dice, 'smooth': 1e-5,
                              'do_bg': False, 'ddp': self.is_ddp},
            soft_skelrec_kwargs={'batch_dice': self.configuration_manager.batch_dice, 'smooth': 1e-5,
                                 'do_bg': False, 'ddp': self.is_ddp},
            ce_kwargs={}, weight_ce=1, weight_dice=1, weight_srec=self.weight_srec,
            ignore_label=self.label_manager.ignore_label, dice_class=MemoryEfficientSoftDiceLoss)
        if self._do_i_compile():
            loss.dc_and_ce.dc = torch.compile(loss.dc_and_ce.dc)
        default_loss = super()._build_loss()          # keeps nnU-Net's deep-supervision weighting
        if isinstance(default_loss, DeepSupervisionWrapper):
            default_loss.loss = loss
            return default_loss
        return loss

    def get_training_transforms(self, *args, **kwargs) -> BasicTransform:
        return add_skeleton_transform(super().get_training_transforms(*args, **kwargs),
                                      self.skeleton_deep_supervision)

    def get_validation_transforms(self, *args, **kwargs) -> BasicTransform:
        return add_skeleton_transform(super().get_validation_transforms(*args, **kwargs),
                                      self.skeleton_deep_supervision)

    def validation_step(self, batch: dict) -> dict:
        # the loss needs the skeleton channel; nnU-Net's online pseudo-Dice must not see it
        target = batch['target']
        target = [i.to(self.device, non_blocking=True) for i in target] if isinstance(target, list) \
            else target.to(self.device, non_blocking=True)
        loss = self.loss
        self.loss = lambda output, _: loss(output, target)
        try:
            return super().validation_step({**batch, 'target': strip_skeleton(target)})
        finally:
            self.loss = loss
