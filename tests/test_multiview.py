"""多视图功能的自动检查，不参与正式训练，也不衡量最终聚类准确率。

使用少量随机图片检查：能否输入模型、原图是否保留、能否更新网络、保存后能否恢复。
"""

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch

from mfcvae import MFCVAE
from multiview import MultiViewFrontend, multiview_model_kwargs


def make_model(enabled=False, model_type='fc_shared', size=8, progressive=False, **kwargs):
    # 创建小规模测试模型，只在 CPU 上做功能检查，不需要下载或训练完整数据集。
    return MFCVAE(
        in_dim=size * size, J_n_mixtures=2, z_j_dim_list=[2, 2],
        n_clusters_j_list=[3, 3], encode_layer_dims=[12], decode_layer_dims=[12],
        device=torch.device('cpu'), n_train_batches_per_epoch=1,
        n_epochs_per_progressive_step=[2, 2], do_progressive_training=progressive,
        model_type=model_type, likelihood_model='Gaussian', multiview_enabled=enabled,
        **kwargs)


class MultiViewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_views_preserve_input_shape_range_and_gradient(self):
        # 覆盖灰度图、彩色图和拉平输入；检查尺寸、像素范围以及原图没有被改写。
        # backward 检查增强计算仍支持反向传播，即训练信号可以传回前面的计算。
        for channels, side, flattened in ((1, 56, False), (1, 32, True), (3, 32, False)):
            with self.subTest(channels=channels, flattened=flattened):
                frontend = MultiViewFrontend(channels * side * side)
                image = torch.rand(2, channels, side, side)
                x = (image.flatten(1) if flattened else image).requires_grad_()
                original = x.detach().clone()
                views = frontend(x)
                self.assertEqual(len(views), 3)
                self.assertIs(views[0], x)
                self.assertTrue(torch.equal(x, original))
                for view in views:
                    self.assertEqual(view.shape, x.shape)
                    self.assertGreaterEqual(view.min().item(), 0)
                    self.assertLessEqual(view.max().item(), 1)
                sum(view.sum() for view in views).backward()
                self.assertTrue(torch.isfinite(x.grad).all())

    def test_training_is_seeded_and_evaluation_does_not_use_rng(self):
        # 相同随机种子应生成相同训练增强；评估模式应完全不抽随机数。
        frontend = MultiViewFrontend(64)
        x = torch.rand(3, 1, 8, 8)
        torch.manual_seed(7)
        first = frontend(x)
        torch.manual_seed(7)
        second = frontend(x)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, second)))
        self.assertFalse(torch.equal(first[1], frontend(x)[1]))
        frontend.eval()
        state = torch.get_rng_state()
        first, second = frontend(x), frontend(x)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, second)))

    def test_disabled_and_identity_modes_match_original_posterior(self):
        # 把两份模型权重设为一样：关闭前端与混合比例为 1 时，编码结果应完全一致。
        baseline = make_model().eval()
        identity = make_model(True, multiview_mix_weight=1).eval()
        identity.load_state_dict(baseline.state_dict(), strict=True)
        x = torch.rand(2, 64)
        state = torch.get_rng_state()
        expected = baseline.encode(x)
        actual = identity.encode(x)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(a, b) for aa, bb in zip(expected, actual)
                            for a, b in zip(aa, bb)))
        self.assertIsNone(baseline.multiview_frontend)

    def test_shared_encoder_fusion(self):
        # 手动分别编码三个视图再平均，核对与模型内部批量处理的结果一致。
        model = make_model(True).eval()
        x = torch.rand(2, 64)
        views = model.multiview_frontend(x)
        features = [model.encoder(view) for view in views]
        expected = [model.fc_mu_q_z_x_list[j](torch.stack([h[j] for h in features]).mean(0))
                    for j in range(2)]
        actual, _ = model.encode(x)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)

    def test_original_reconstruction_target_and_backward(self):
        # 覆盖 CMNIST 实际使用的 56×56 卷积输入，以及拉平输入的全连接模型。
        # 同时打开渐进训练，确认逐步启用不同聚类角度的原有机制仍能运行。
        for model_type, side in (('conv_vlae', 56), ('fc_shared', 8)):
            with self.subTest(model_type=model_type):
                model = make_model(True, model_type, side, progressive=True)
                x = torch.rand(2, 1, side, side)
                if model_type == 'fc_shared':
                    x = x.flatten(1)
                original = x.clone()
                x_hat, distributions, latents = model(x, 0, 0)
                loss_values = model.compute_loss_5terms(
                    x.flatten(1), x_hat.flatten(1), distributions, latents, 0)
                loss = loss_values[0]
                # 独立用“原图”计算重建得分，核对模型没有偷偷改成重建增强图。
                expected_log_likelihood = torch.distributions.Normal(
                    x_hat.flatten(1), model.sigma_multiplier_p_x_z
                ).log_prob(original.flatten(1)).sum(-1).mean()
                torch.testing.assert_close(loss_values[1], expected_log_likelihood)
                self.assertTrue(torch.equal(x, original))
                self.assertEqual([p.shape for p in model.compute_q_c_j_x(latents)],
                                 [torch.Size([2, 3]), torch.Size([2, 3])])
                loss.backward()
                gradients = [p.grad for p in model.encoder.parameters() if p.grad is not None]
                self.assertTrue(gradients)
                self.assertTrue(all(torch.isfinite(g).all() for g in gradients))

    def test_gmm_initialization_uses_frontend(self):
        # GMM（高斯混合模型）负责初始化各簇的位置；检查初始化也经过同一个前端，
        # 避免初始化与正式训练使用两套输入处理方式。
        model = make_model(True)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.rand(12, 1, 8, 8), torch.zeros(12)),
            batch_size=6)
        with patch.object(model.multiview_frontend, 'forward',
                          wraps=model.multiview_frontend.forward) as frontend:
            model.initialize_p_z_c_params_with_gmm(loader, 'fc_shared', -1, -1)
        self.assertEqual(frontend.call_count, len(loader))
        self.assertTrue(all(torch.isfinite(p).all() for p in model.mu_p_z_j_c_j_list))

    def test_checkpoint_loader_restores_frontend_and_accepts_legacy(self):
        # checkpoint 是保存了权重和配置的模型文件。
        # 模拟保存再加载：新模型恢复增强设置；旧模型没有这些配置也应正常加载。
        from load_model import load_model_from_save_dict

        for enabled in (False, True):
            model = make_model(enabled).eval()
            args = Namespace(
                dataset='fast_cmnist', cmnist_image_size=8, batch_size=2, seed=0,
                J_n_mixtures=2, z_j_dim_list=[2, 2], n_clusters_j_list=[3, 3],
                encode_layer_dims=[12], decode_layer_dims=[12],
                sigma_multiplier_p_x_z=0.6, cov_type_p_z_c='diag', init_type_p_z_c='gmm',
                init_off_diag_cov_p_z_c=False, model_type='fc_shared', fix_pi_p_c=False,
                n_epochs_per_progressive_step=[2, 2], n_batches_fade_in=15000,
                gamma_kl_z_pretrain=0., gamma_kl_c_pretrain=0.,
                do_progressive_training=False, do_fc_batch_norm=False)
            if enabled:
                args.multiview_enabled = True
                args.multiview_mix_weight = 0.6
                model.multiview_frontend.mix_weight = 0.6
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'model.pt'
                torch.save({'args': args, 'state_dict': model.state_dict()}, path)
                with patch('load_model.Fast_CMNIST', return_value=list(range(4))):
                    restored, _ = load_model_from_save_dict(path, map_location='cpu')
                restored.eval()
                self.assertEqual(restored.multiview_frontend is not None, enabled)
                x = torch.rand(2, 64)
                for a, b in zip(model.encode(x)[0], restored.encode(x)[0]):
                    torch.testing.assert_close(a, b)
        self.assertFalse(multiview_model_kwargs(Namespace())['multiview_enabled'])

    def test_invalid_settings_fail_early(self):
        # 越界数值或无效数字应立即报错，而不是带着错误配置继续训练。
        for kwargs in ({'mix_weight': -0.1}, {'brightness': float('nan')}, {'contrast': 2}):
            with self.assertRaises(ValueError):
                MultiViewFrontend(64, **kwargs)


if __name__ == '__main__':
    unittest.main()
