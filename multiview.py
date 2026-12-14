"""给同一张图片生成几种轻微变化的版本，供 MFCVAE 的编码器一起观察。
借鉴DDMC的多视图输入方法：让MFCVAE同时看一张图的三个版本，再综合他们的特征。

这里的“视图”只是同一张图片的不同版本，并不是其他样本或其他摄像机的照片。
模块只负责准备输入，不负责聚类，也不改变训练时用作重建答案的原图。
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class MultiViewFrontend(nn.Module):
    """负责生成三个视图：原图、调亮度/对比度后与原图混合的图、模糊后与原图混合的图。

    输入像素应已缩放到 [0, 1]。支持方形灰度图和彩色图，也支持拉平成一行的图片。
    不做裁剪、旋转或翻转，避免改变 CMNIST 中左右数字的位置和含义。
    混合比例由配置固定，不参与学习；这里只借用了 DDMC 的多视图思路。

    没有可学习参数，增强强度由超参数控制，不会通过反向传播学习。
    """

    def __init__(self, in_dim, mix_weight=0.7, brightness=0.15, contrast=0.15):
        """
        in_dim: 输入图片的像素总数，灰度图为 H*W，彩色图为 3*H*W。
        mix_weight: 混合比例，0 表示只保留增强图，1 表示只保留原图。默认 0.7：增强图占 30%，原图占 70%。 - 加权混合控制增强强度，降低破坏有效聚类信息的风险。
        brightness: 光度变换强度，0 表示不变，1 表示亮度在 [0, 2] 范围内随机变化。默认 0.15：亮度在 [0.85, 1.15] 范围内随机变化。
        contrast: 对比度变换强度，0 表示不变，1 表示对比度在 [0, 2] 范围内随机变化。默认 0.15：对比度在 [0.85, 1.15] 范围内随机变化。
        """
        super().__init__()
        # 超参数合法性检查：三个配置都必须在 0 到 1 之间；提前报错，避免错误配置跑到训练中途才出问题。
        for name, value in (('mix_weight', mix_weight), ('brightness', brightness),
                            ('contrast', contrast)):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('multiview {} must be in [0, 1]'.format(name))
        # in_dim 是一张图片的像素值总数。例如 56×56 灰度图有 3136 个值，
        # 32×32 RGB 彩色图有 3×32×32=3072 个值。这里据此恢复通道数和边长。
        side = int(math.sqrt(in_dim))
        if side * side == in_dim:   # 优先按正方形灰度图判断
            self.image_shape = (1, side, side)
        else:   # 否则按正方形 RGB 彩色图判断
            side = int(math.sqrt(in_dim // 3))
            if 3 * side * side != in_dim:
                raise ValueError('multiview requires square grayscale or RGB images')
            self.image_shape = (3, side, side)
        self.mix_weight = mix_weight
        self.brightness = brightness
        self.contrast = contrast

    def forward(self, x):
        # 生成三个视图
        # 两种输入格式：[图片数B, 拉平后的像素值C*H*W] (ndim=2) 或 [图片数B, 通道数C, 高H, 宽W] (ndim=4)。如果不匹配抛出ERROR
        if x.ndim not in (2, 4) or tuple(x.shape[1:]) not in (
                (self.image_shape[0] * self.image_shape[1] * self.image_shape[2],), self.image_shape):
            raise ValueError('multiview input shape does not match in_dim')
        # 比例为 1 表示完全保留原图，直接走单视图路径，也不消耗随机数。
        if self.mix_weight == 1:    # view1：退化分支，不进行增强
            return (x,)
        # 暂时恢复图片形状 [B, C, H, W] 以便模糊等操作；返回前恢复调用者原来的输入形状。
        image = x.reshape(x.shape[0], *self.image_shape)
        if self.training:   # 训练阶段
            # 每张图片独立抽取变化强度，同一张图的所有像素共用一组系数。
            # 默认强度 0.15 对应系数 [0.85, 1.15]；不会移动或交换左右数字。
            shape = (image.shape[0], 1, 1, 1)   # (B, 1, 1, 1)
            brightness = 1 + (2 * torch.rand(shape, device=x.device, dtype=x.dtype) - 1) * self.brightness  # view2：光度变换图 - 尝试降低模型对亮度、对比度的敏感性，避免聚类被光照条件干扰。
            contrast = 1 + (2 * torch.rand(shape, device=x.device, dtype=x.dtype) - 1) * self.contrast
        else:   # 测试阶段
            # 测试时固定为稍亮、对比度稍低，避免每次评估抽到不同增强而难以比较。
            brightness = 1 + self.brightness
            contrast = 1 - self.contrast
        # 围绕每个通道的平均亮度（参考中心）调整对比度，再调亮度；限制结果仍在 [0, 1]。
        # 这些计算生成新张量，不会把传进来的原图 x 改掉。
        mean = image.mean(dim=(-2, -1), keepdim=True)
        photometric = ((image - mean) * contrast + mean) * brightness
        photometric = photometric.clamp(0, 1)   # 光度变换图
        # 用周围 3×3 个像素的平均值轻微模糊；边缘复制一圈，保证图片尺寸不变。
        blurred = F.avg_pool2d(F.pad(image, (1, 1, 1, 1), mode='replicate'), 3, stride=1)   # view3: 轻微模糊图 - 尝试降低模型对局部高频细节的依赖
        weight = self.mix_weight
        # 每张增强图只和它自己的原图混合，不会混入其他样本。
        # 默认 0.7：混合图 = 70% 原图 + 30% 增强图。原图也单独作为第一个视图保留。
        return (x,) + tuple(
            (weight * image + (1 - weight) * augmented).reshape_as(x)
            for augmented in (photometric, blurred)
        )
        # tuple 第一个视图：原始输入 x 本身（保持原样）。
        # 第二个视图：0.7 * 原图 + 0.3 * 光度变换图。
        # 第三个视图：0.7 * 原图 + 0.3 * 模糊图。


# 配置兼容层，统一默认值：旧配置没有这些字段时，自动关闭新功能，继续使用原版模型。
MULTIVIEW_DEFAULTS = dict(multiview_enabled=False, multiview_mix_weight=0.7,
                          multiview_brightness=0.15, multiview_contrast=0.15)

# 配置兼容层
def multiview_model_kwargs(args):
    """从训练配置中取出多视图选项，交给模型；旧配置缺少的选项使用默认值。

    训练和加载保存的模型都调用它，保证两处对开关和增强强度的解释一致。
    """
    return {name: getattr(args, name, default)
            for name, default in MULTIVIEW_DEFAULTS.items()}
