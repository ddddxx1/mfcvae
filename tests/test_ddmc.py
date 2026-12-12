"""用 CPU 检查 DDMC 的训练、冻结、数据流和评估报告。"""
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from ddmc import DDMC, hsic
from evaluation.ddmc_report import DDMCReport
from load_model import load_model_from_save_dict
from mfcvae import MFCVAE


class DDMCTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_enrc_shapes(self):
        # 覆盖双数字的卷积版和全连接版，以及交通标志、两种物体实验和火柴人。
        for channels, side, clusters in [(1, 56, [10, 10]), (1, 32, [10, 10]),
                                         (3, 32, [4, 2]), (3, 32, [6, 2]),
                                         (3, 32, [6, 3]), (1, 20, [3, 3])]:
            model = DDMC(channels * side ** 2, clusters).eval()
            x = torch.rand(2, channels, side, side)
            with torch.no_grad():
                y = model(x)
                self.assertEqual(y.shape, x.shape)
                torch.testing.assert_close(y.flatten(1), model(x.flatten(1)))
                self.assertEqual([len(c) for c in model.centers], clusters)
        self.assertEqual(hsic([x[:1], x[:1]]).item(), 0)

    def test_checkpoint_encoder_input(self):
        # 旧 checkpoint 缺少 DDMC 开关时直接编码原图。
        options = dict(J_n_mixtures=2, z_j_dim_list=[2, 2], n_clusters_j_list=[3, 2],
                       encode_layer_dims=[12], decode_layer_dims=[12], model_type='fc_shared',
                       sigma_multiplier_p_x_z=0.6, cov_type_p_z_c='diag', init_type_p_z_c='gmm',
                       init_off_diag_cov_p_z_c=False, fix_pi_p_c=False, do_fc_batch_norm=False,
                       n_epochs_per_progressive_step=[2, 2], n_batches_fade_in=15000,
                       gamma_kl_z_pretrain=0., gamma_kl_c_pretrain=0., do_progressive_training=False)
        x = torch.rand(2, 32 * 32)
        for enabled in (False, True):
            with self.subTest(ddmc=enabled), tempfile.TemporaryDirectory() as folder:
                args = Namespace(dataset='fast_cmnist', cmnist_image_size=32, batch_size=2, **options)
                if enabled:
                    args.ddmc_enabled = True
                model = MFCVAE(in_dim=32 * 32, device=torch.device('cpu'), n_train_batches_per_epoch=2,
                               likelihood_model='Gaussian', activation_x_hat_z='sigmoid',
                               ddmc_enabled=enabled, **options).eval()
                path = Path(folder) / 'model.pt'
                torch.save({'args': args, 'state_dict': model.state_dict()}, path)
                with patch('load_model.Fast_CMNIST', return_value=range(4)):
                    restored, _ = load_model_from_save_dict(path, map_location='cpu')
                self.assertEqual(restored.ddmc is not None, enabled)
                with patch.object(restored.encoder, 'forward', wraps=restored.encoder.forward) as encode:
                    restored.eval().encode(x)
                    encode.assert_called_once()
                    torch.testing.assert_close(encode.call_args[0][0], model.ddmc(x) if enabled else x)

    def test_train_freeze_and_report(self):
        torch.manual_seed(7)
        model = MFCVAE(in_dim=400, J_n_mixtures=2, z_j_dim_list=[2, 2],
                       n_clusters_j_list=[3, 2], encode_layer_dims=[12], decode_layer_dims=[12],
                       device=torch.device('cpu'), n_train_batches_per_epoch=2,
                       n_epochs_per_progressive_step=[2, 2], model_type='fc_shared',
                       do_progressive_training=False, ddmc_enabled=True)
        x = torch.rand(13, 400)
        original = x.clone()
        loader = DataLoader(TensorDataset(x, torch.zeros(len(x))), batch_size=6, shuffle=True)
        frontend = model.ddmc
        before = frontend.mix_logits.detach().clone()
        history = frontend.fit(loader, 2, 7)
        self.assertTrue((before != frontend.mix_logits).all())
        self.assertGreater(history[-1]['cluster'], 0)
        self.assertIn('changed', history[-1])
        self.assertFalse(any(p.requires_grad for p in frontend.parameters()))
        model.train()
        self.assertFalse(frontend.training)
        # 直接抓取编码器输入，验证它等于前端输出，且原始重建目标没被覆盖。
        seen = []
        hook = model.encoder.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
        model.encode(x)
        hook.remove()
        torch.testing.assert_close(x, original)
        self.assertEqual(len(seen), 1)
        torch.testing.assert_close(seen[0], frontend(x))
        restored = DDMC(400, [3, 2]).eval()
        restored.load_state_dict(frontend.state_dict())
        torch.testing.assert_close(restored(x), seen[0])
        for a, b in zip(restored.centers, frontend.centers):
            torch.testing.assert_close(a, b)
        report = {'n_samples': len(x)}
        trace = DDMCReport(frontend)
        for batch, _ in loader:
            model.encode(batch)
        with tempfile.TemporaryDirectory() as folder:
            trace.save(report, Namespace(ddmc_history=history), Path(folder), 'sample', torch.zeros(13, 2).numpy())
            self.assertTrue((Path(folder) / 'sample_ddmc_steps.png').is_file())
            json.dumps(report, allow_nan=False)
            self.assertEqual(report['ddmc']['brightness'], frontend.brightness)
            self.assertEqual(report['ddmc']['contrast'], frontend.contrast)
            for view in report['ddmc']['views']:
                self.assertEqual(sum(view['cluster_counts']), len(x))
            self.assertIsNone(frontend.observer)
