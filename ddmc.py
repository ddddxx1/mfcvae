"""DDMC 前端。算法见 https://arxiv.org/abs/2402.05310 第 3 节。
训练只读取图片。每个视图有自己的连续变量和聚类中心，两个视图共享离散角度变量。
"""
import math

import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader


def hsic(views):
    """用线性核测量两个视图的依赖程度。先中心化，再按像素数归一化以兼容不同尺寸。"""
    if len(views[0]) < 2:
        return views[0].new_zeros(())
    kernels = []
    for view in views:
        pixels = view.flatten(1)
        centered = pixels - pixels.mean(0)
        kernels.append(centered @ centered.T / pixels.size(1))
    return (kernels[0] * kernels[1]).sum() / (len(views[0]) - 1) ** 2


class DDMC(nn.Module):
    def __init__(self, in_dim, clusters, brightness=0.15, contrast=0.15):
        super().__init__()
        if len(clusters) != 2:
            raise ValueError('ENRC 的 DDMC 需要两个聚类角度')
        if not (0 <= brightness <= 1 and 0 <= contrast <= 1):
            raise ValueError('DDMC brightness and contrast must be in [0, 1]')
        self.brightness = brightness
        self.contrast = contrast
        for channels in (1, 3):
            side = int(math.sqrt(in_dim // channels))
            if channels * side ** 2 == in_dim:
                break
        else:
            raise ValueError('DDMC requires square grayscale or RGB images')
        self.image_shape = (channels, side, side)
        self.mix_logits = nn.Parameter(torch.tensor([0.85, -0.85]))
        # 20×20 只下采样两次，32×32 和 56×56 下采样三次，解码时逐层恢复尺寸。
        widths = [channels, 32, 64] + ([64] if side % 8 == 0 else [])
        size = side // (2 ** (len(widths) - 1))
        flat = 64 * size * size
        down, up = [], []
        for a, b in zip(widths, widths[1:]):
            down.extend([nn.Conv2d(a, b, 4, 2, 1), nn.ReLU()])
            up = [nn.ConvTranspose2d(b, a, 4, 2, 1), nn.ReLU()] + up
        up[-1] = nn.Sigmoid()
        self.encoder = nn.Sequential(*down, nn.Flatten(), nn.Linear(flat, 256), nn.ReLU())
        # 每个头输出 10 个均值和 10 个对数方差。两个隐藏向量合起来预测共享角度。
        self.posterior = nn.ModuleList([nn.Linear(256, 20) for _ in clusters])
        self.aspect = nn.Linear(512, 2)
        self.decoder = nn.Sequential(nn.Linear(12, 256), nn.ReLU(), nn.Linear(256, flat),
                                     nn.ReLU(), nn.Unflatten(1, (64, size, size)), *up)
        # 中心随 checkpoint 保存，但不会被 Adam 更新。两个视图允许不同簇数。
        self.register_buffer('centers0', torch.zeros(clusters[0], 10))
        self.register_buffer('centers1', torch.zeros(clusters[1], 10))
        self.observer = None

    @property
    def centers(self):
        return self.centers0, self.centers1

    def _mix_views(self, x):
        """训练时逐图随机调整光照，冻结后固定光照。两路混合比例均由 DDMC 学习。"""
        image = x.reshape(x.size(0), *self.image_shape)
        if self.training:
            shape = (image.size(0), 1, 1, 1)
            brightness = 1 + (2 * torch.rand(shape, device=x.device, dtype=x.dtype) - 1) * self.brightness
            contrast = 1 + (2 * torch.rand(shape, device=x.device, dtype=x.dtype) - 1) * self.contrast
        else:
            brightness = 1 + self.brightness
            contrast = 1 - self.contrast
        mean = image.mean(dim=(-2, -1), keepdim=True)
        light = (((image - mean) * contrast + mean) * brightness).clamp(0, 1)
        blur = F.avg_pool2d(F.pad(image, (1, 1, 1, 1), mode='replicate'), 3, stride=1)
        return [w * image + (1 - w) * aug
                for w, aug in zip(self.mix_logits.sigmoid(), (light, blur))]

    def encode_views(self, x):
        views = self._mix_views(x)
        hidden = self.encoder(torch.cat(views)).chunk(2)
        means, logvars = [], []
        for head, h in zip(self.posterior, hidden):
            mean, logvar = head(h).chunk(2, dim=1)
            means.append(mean)
            logvars.append(logvar.clamp(-10, 10))
        logits = self.aspect(torch.cat(hidden, dim=1))
        return views, means, logvars, logits

    def reconstruct(self, means, logvars, logits):
        # 训练时重参数化采样。冻结后直接使用均值及概率最大的角度，保证评估可重复。
        if self.training:
            z = [m + torch.randn_like(m) * (v / 2).exp() for m, v in zip(means, logvars)]
            c = F.gumbel_softmax(logits, tau=0.67)
        else:
            z = means
            c = F.one_hot(logits.argmax(1), 2).to(logits)
        inputs = [torch.cat([feature, c], dim=1) for feature in z]
        return self.decoder(torch.cat(inputs)).chunk(2)

    def forward(self, x):
        views, means, logvars, logits = self.encode_views(x)
        images = self.reconstruct(means, logvars, logits)
        # 只合并同一张图的两次重建。恢复调用者的格式，兼容全连接和卷积 MFCVAE。
        fused = (images[0] + images[1]) / 2
        if self.observer is not None:
            self.observer(x.reshape_as(fused), views, means, logits.softmax(1), images, fused)
        return fused.reshape_as(x)

    def objective(self, x, progress, clustering, beta_scale):
        views, means, logvars, logits = self.encode_views(x)
        images = self.reconstruct(means, logvars, logits)
        # 公式 3.7–3.8。重建误差按空间像素数缩放，KL 容量随训练进度增加。
        area = views[0].size(-1) ** 2
        # 目标端停止梯度，混合权重通过编码路径和 HSIC 学习，兼容旧版 PyTorch 的 BCE。
        recon = torch.stack([F.binary_cross_entropy(y, v.detach()) for y, v in zip(images, views)]) * area
        beta = beta_scale * recon.detach() / recon.detach().max().clamp_min(1e-8)
        kl_z = torch.stack([0.5 * (m.square() + v.exp() - v - 1).sum(1).mean()
                            for m, v in zip(means, logvars)])
        kl_c = math.log(2) + (logits.softmax(1) * logits.log_softmax(1)).sum(1).mean()
        capacity = (kl_z - 5 * progress).abs() + (kl_c - math.log(2) * progress).abs()
        fine = (recon + beta * capacity).sum()
        coarse = hsic(views)
        # M 步按最近中心更新样本归属。下一次梯度更新将表示拉向选中的固定中心。
        cluster = x.new_zeros(())
        if clustering:
            for mean, centers in zip(means, self.centers):
                nearest = torch.cdist(mean.detach(), centers).argmin(1)
                cluster = cluster + (mean - centers[nearest]).square().sum(1).mean()
        loss = (fine + cluster) / area + coarse
        return loss, torch.stack([loss, coarse, recon.mean(), kl_z.mean(), kl_c, cluster]).detach()

    @torch.no_grad()
    def assign(self, ordered_loader, initialize, seed):
        # 按数据集顺序比较相邻两轮的簇号，避免打乱顺序或随机增强造成虚假的变动。
        self.eval()
        batches = [self.encode_views(x.to(self.mix_logits))[1] for x, _ in ordered_loader]
        labels = []
        for features, centers in zip(zip(*batches), self.centers):
            z = torch.cat(features)
            if initialize:
                km = KMeans(n_clusters=len(centers), n_init=10, random_state=seed).fit(z.cpu().numpy())
                centers.copy_(torch.as_tensor(km.cluster_centers_))
            labels.append(torch.cdist(z, centers).argmin(1))
        return torch.stack(labels)

    def fit(self, loader, epochs, seed, beta_scale=30.):
        """先预热 VAE，再固定 KMeans 中心交替优化，最后冻结整个前端。"""
        if not math.isfinite(beta_scale) or beta_scale <= 0:
            raise ValueError('ddmc_beta 必须是正数')
        if epochs < 2:
            raise ValueError('ddmc_epochs 至少为 2，需要预热和聚类两个阶段')
        ordered = DataLoader(loader.dataset, batch_size=loader.batch_size, shuffle=False)
        optimizer = torch.optim.Adam(self.requires_grad_(True).parameters(), lr=5e-4)
        warmup = max(1, epochs // 3)
        history = []
        previous = None
        for epoch in range(epochs):
            self.train()
            totals = 0
            for i, (x, _) in enumerate(loader):
                x = x.to(self.mix_logits)
                progress = min(1., (epoch * len(loader) + i + 1) / (warmup * len(loader)))
                optimizer.zero_grad()
                loss, metrics = self.objective(x, progress, epoch >= warmup, beta_scale)
                loss.backward()
                optimizer.step()
                totals = totals + metrics * len(x)
            row = dict(zip(('loss', 'hsic', 'recon', 'kl_z', 'kl_c', 'cluster'),
                           (totals / len(loader.dataset)).tolist()))
            row['epoch'] = epoch + 1
            row['weights'] = self.mix_logits.detach().sigmoid().tolist()
            if epoch + 1 >= warmup:
                labels = self.assign(ordered, previous is None, seed)
                if previous is not None:
                    row['changed'] = (labels != previous).float().mean().item()
                row['active_clusters'] = [len(ids.unique()) for ids in labels]
                previous = labels
            history.append(row)
            print('DDMC', row, flush=True)
            # 如果整个视图只剩一个簇，簇号不变也不能说明成功收敛。
            if row.get('changed', 1.) < 0.0005 and min(row['active_clusters']) > 1:
                break
        self.eval().requires_grad_(False)
        self.zero_grad()
        return history
