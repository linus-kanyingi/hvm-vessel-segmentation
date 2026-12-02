"""Other 3D architectures inside the nnU-Net v2 pipeline (same data, splits, preprocessing, augmentation,
patch size, loss and epochs as the nnU-Net baseline; only the network, and for transformers the optimizer, change).

  nnUNetTrainerSwinUNETR  : MONAI SwinUNETR (feature_size 48), AdamW lr 1e-4 (transformers do not train well
                            with nnU-Net's SGD lr 0.01)
  nnUNetTrainerSegResNet  : MONAI SegResNet (init_filters 32), nnU-Net default SGD
  nnUNetTrainerMedNeXt    : MedNeXt-B, kernel 3 (MONAI implementation, or the official nnunet_mednext package),
                            nnU-Net default SGD

These networks return one output (no deep supervision), so deep supervision is switched off in the trainer.
Checkpoint every 10 epochs (2-day job limit), like nnUNetTrainer_save10.
Install: copy into $(nnunetv2 dir)/training/nnUNetTrainer/variants/ and `pip install monai`.
Train:   nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainerSwinUNETR      (or via scripts/train.sbatch)
"""
import inspect

import torch
from torch import nn

from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


def _kw(cls, **kw):
    """keep only the keyword arguments this library version accepts (MONAI signatures change between releases)"""
    ok = inspect.signature(cls.__init__).parameters
    return {k: v for k, v in kw.items() if k in ok}


class _SingleOutputTrainer(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.enable_deep_supervision = False
        self.save_every = 10
        self.print_to_log_file(f'patch size {self.configuration_manager.patch_size}, network {type(self).__name__}')

    def set_deep_supervision_enabled(self, enabled: bool):
        pass   # these networks have no deep-supervision switch


class nnUNetTrainerSwinUNETR(_SingleOutputTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = 1e-4
        self.weight_decay = 1e-5

    @staticmethod
    def build_network_architecture(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                   num_input_channels, num_output_channels, enable_deep_supervision=True) -> nn.Module:
        from monai.networks.nets import SwinUNETR
        return SwinUNETR(**_kw(SwinUNETR, in_channels=num_input_channels, out_channels=num_output_channels,
                               feature_size=48, spatial_dims=3, use_checkpoint=True,
                               img_size=(96, 160, 160)))          # img_size only for old MONAI versions

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.initial_lr, weight_decay=self.weight_decay)
        return optimizer, PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)


class nnUNetTrainerSegResNet(nnUNetTrainerSwinUNETR):   # AdamW 1e-4: SGD 0.01 diverged
    @staticmethod
    def build_network_architecture(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                   num_input_channels, num_output_channels, enable_deep_supervision=True) -> nn.Module:
        from monai.networks.nets import SegResNet
        return SegResNet(spatial_dims=3, init_filters=32, in_channels=num_input_channels,
                         out_channels=num_output_channels, blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1))


class nnUNetTrainerMedNeXt(_SingleOutputTrainer):
    @staticmethod
    def build_network_architecture(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                   num_input_channels, num_output_channels, enable_deep_supervision=True) -> nn.Module:
        try:   # MONAI implementation; MedNeXt-B settings from Roy et al. (MICCAI 2023)
            from monai.networks.nets import MedNeXt
            return MedNeXt(spatial_dims=3, init_filters=32, in_channels=num_input_channels,
                           out_channels=num_output_channels, encoder_expansion_ratio=(2, 3, 4, 4),
                           decoder_expansion_ratio=(4, 4, 3, 2), bottleneck_expansion_ratio=4, kernel_size=3,
                           deep_supervision=False, use_residual_connection=True, blocks_down=(2, 2, 2, 2),
                           blocks_bottleneck=2, blocks_up=(2, 2, 2, 2))
        except ImportError:   # official package: pip install git+https://github.com/MIC-DKFZ/MedNeXt
            from nnunet_mednext import create_mednext_v1
            return create_mednext_v1(num_input_channels, num_output_channels, 'B', kernel_size=3,
                                     deep_supervision=False)


class nnUNetTrainerUNETR(nnUNetTrainerSwinUNETR):
    """(for Vanessa) MONAI UNETR, ViT-B encoder with 16^3 tokens; AdamW lr 1e-4 like SwinUNETR.
    UNETR needs a fixed input size: the nnU-Net patch size (96, 160, 160) from the HVM plans."""
    @staticmethod
    def build_network_architecture(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                   num_input_channels, num_output_channels, enable_deep_supervision=True) -> nn.Module:
        from monai.networks.nets import UNETR
        return UNETR(**_kw(UNETR, in_channels=num_input_channels, out_channels=num_output_channels,
                           img_size=(96, 160, 160), feature_size=16, hidden_size=768, mlp_dim=3072, num_heads=12,
                           proj_type='conv', pos_embed='conv', norm_name='instance', res_block=True, spatial_dims=3))
