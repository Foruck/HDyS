import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

# GroundLink does not need the MINT muscle groups.
with patch.dict(sys.modules, {'utils.correspond': SimpleNamespace(mint_group_idx={})}):
    from models import get_loss, get_model


def small_model():
    point = dict(dim=8, num_head=2, num_layers=1, norm='layer')

    def mlp(width, outdim=8):
        return dict(units=[width, 8], outdim=outdim, acti='relu', norm='layer')

    config = dict(
        NAME='MoTrastAEFD_Large', dim=8, num_head=2, num_layers=1,
        mar_config=point, joi_config=point,
        bio_config=mlp(69), smp_config=mlp(225),
        sim_config=mlp(8, 72), rea_config=mlp(8, 17),
        mus_config=mlp(8, 402), emg_config=mlp(8, 8),
        smpang_config=mlp(8, 75), bioang_config=mlp(8, 23),
        joiang_config=mlp(8, 69), composer_config=mlp(16),
    )
    return get_model(OmegaConf.create({'MODEL': config}))


class GroundLinkSequenceTest(unittest.TestCase):
    def test_predictions_and_frame_embeddings(self):
        model = small_model().eval()
        batch = {
            'smp': torch.randn(2, 3, 25, 9),
            'joi': torch.randn(2, 3, 24, 9),
            'mar': torch.randn(2, 3, 8, 9),
        }
        output = model(batch, 'glink')
        for source in ('smp', 'joi', 'mar'):
            self.assertEqual(output['grf_' + source].shape, (2, 3, 6))
            self.assertEqual(output['z_' + source].shape, (6, 8))

        criterion = get_loss(OmegaConf.create({'weight_dict': {}}))
        loss = criterion.loss_nce(output, 'glink')['L_nce_glink']
        self.assertTrue(torch.isfinite(loss))
