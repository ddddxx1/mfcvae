"""记录实际送入 MFCVAE 的那次前向计算，不重复采样，也不在测试集上拟合中心。"""
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from ddmc import hsic


class DDMCReport:
    def __init__(self, frontend):
        self.frontend = frontend
        self.examples = None
        self.count = 0
        self.assignments = []
        self.totals = 0
        if frontend is not None:
            self.histograms = [torch.zeros(len(c), dtype=torch.long) for c in frontend.centers]
            frontend.observer = self.observe

    def observe(self, original, views, means, probs, images, fused):
        # 每个批次只累加统计量。最多保留前六张图，避免整套数据常驻显存。
        delta = (fused - original).abs()
        stats = [delta.mean(), hsic(views), probs[:, 0].mean(), probs[:, 1].mean()]
        assignments = []
        for i, centers in enumerate(self.frontend.centers):
            distances, ids = torch.cdist(means[i], centers).min(1)
            self.histograms[i] += torch.bincount(ids.cpu(), minlength=len(centers))
            assignments.append(ids)
            stats.extend([(views[i] - original).abs().mean(),
                          (images[i] - views[i]).abs().mean(), distances.mean()])
        self.totals = self.totals + torch.stack(stats).detach() * len(original)
        self.count += len(original)
        self.assignments.append(torch.stack(assignments, dim=1).cpu())
        if self.examples is None:
            self.examples = torch.stack([t[:6].detach().cpu() for t in
                                         (original, *views, *images, fused, delta)], dim=1)
            self.details = dict(aspect_probabilities=probs[:6].tolist(),
                                view_clusters=torch.stack(assignments, dim=1)[:6].tolist(),
                                continuous_means=torch.stack(means, dim=1)[:6].tolist())

    def save(self, report, args, folder, prefix, labels):
        if self.frontend is None:
            return
        self.frontend.observer = None
        if self.count != report['n_samples']:
            raise ValueError('DDMC 记录的样本数与评估样本数不一致')
        path = folder / f'{prefix}_ddmc_steps.png'
        titles = ['Original', 'Light mix', 'Blur mix', 'Recon 1', 'Recon 2', 'Encoder input', 'Abs. change']
        fig, axes = plt.subplots(len(self.examples), len(titles), squeeze=False,
                                 figsize=(12, 1.7 * len(self.examples)))
        for row, samples in enumerate(self.examples):
            for col, image in enumerate(samples):
                ax = axes[row, col]
                ax.imshow(image.permute(1, 2, 0).squeeze(-1).numpy(), cmap='gray', vmin=0, vmax=1)
                ax.axis('off')
                if row == 0:
                    ax.set_title(titles[col])
        fig.tight_layout()
        fig.savefig(path, dpi=140)
        plt.close(fig)
        values = (self.totals / self.count).tolist()
        # 只在评估结束后对照真实标签。ARI 不依赖簇编号，接近 1 表示两路分组接近相同。
        ids = torch.cat(self.assignments).numpy()
        report['ddmc'] = {
            'between_views_ari': adjusted_rand_score(ids[:, 0], ids[:, 1]),
            'nmi_by_view_and_label': [
                [normalized_mutual_info_score(view, label) for label in labels.T] for view in ids.T],
            'beta': getattr(args, 'ddmc_beta', 30.),
            'brightness': self.frontend.augment.brightness,
            'contrast': self.frontend.augment.contrast,
            'steps_png': path.name,
            'steps': ['原图', '亮度对比度混合', '模糊混合', '重建一', '重建二', '两路均值进入编码器', '与原图的绝对差'],
            'encoder_input_mae': values[0], 'sample_weighted_batch_hsic': values[1],
            'mean_aspect_probabilities': values[2:4],
            'views': [
                dict(active_clusters=int((self.histograms[i] > 0).sum()), original_weight=w,
                     mixed_vs_original_mae=values[4 + 3*i],
                     reconstruction_mae=values[5 + 3*i], mean_center_distance=values[6 + 3*i],
                     cluster_counts=self.histograms[i].tolist())
                for i, w in enumerate(self.frontend.mix_logits.sigmoid().tolist())],
            'examples': self.details,
            'training_history': getattr(args, 'ddmc_history', []),
        }
        for i, counts in enumerate(self.histograms):
            if (counts > 0).sum() == 1:
                print(f'注意：DDMC 视图 {i+1} 的所有评估样本都落入同一簇，请检查训练历史和重建图')
        print(f'DDMC 处理图 {path}，编码器输入相对原图的平均绝对变化 {values[0]:.5f}')
