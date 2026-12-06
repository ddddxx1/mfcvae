
import torch
import torch.nn as nn
import torch.distributions as D
from torch.nn import functional as F
from torch.distributions.utils import logits_to_probs, probs_to_logits
import torch.nn.utils.weight_norm as wn
import math
import numpy as np
from sklearn.mixture import GaussianMixture

from utils import build_fc_network, softplus_inverse, softplus_inverse_numpy, build_cnn_network
from typing import List


def _image_spec(in_dim: int):
    """返回支持的卷积输入的通道数和边长。"""
    specs = {
        784: (1, 28),
        3072: (3, 32),
        3136: (1, 56),
    }
    try:
        return specs[in_dim]
    except KeyError as error:
        raise ValueError(
            "conv_vlae supports 28x28 grayscale, 32x32 RGB, and 56x56 grayscale inputs; "
            f"received in_dim={in_dim}."
        ) from error


class ResidualConvBlock(nn.Module):
    """
    残差卷积模块，帮助网络提取特征

    网络不需要完全重新学习一个特征表示，而是可以在原始特征的基础上学习需要补充或修改的信息。
    改善梯度传播
    """
    def __init__(self, n_channels: int, activation: str = 'relu'):
        super(ResidualConvBlock, self).__init__()

        net = []
        net.append(nn.Conv2d(n_channels, n_channels, 3, 1, 1, bias=True))  # Conv2D(in_channels, out_channels, kernel_size, stride=1, padding=0,...)
        if activation == 'relu':
            net.append(nn.ReLU())
        elif activation == 'leaky_relu':
            net.append(nn.LeakyReLU())
        elif activation == 'elu':
            net.append(nn.ELU())
        net.append(nn.BatchNorm2d(n_channels))
        net.append(nn.Conv2d(n_channels, n_channels, 1, bias=True))
        if activation == 'relu':
            net.append(nn.ReLU())
        elif activation == 'leaky_relu':
            net.append(nn.LeakyReLU())
        elif activation == 'elu':
            net.append(nn.ELU())
        net.append(nn.BatchNorm2d(n_channels))

        self.block = nn.Sequential(*net)

    def forward(self, x):
        return x + self.block(x)


class CONVvlaeEncoderCelebA(nn.Module):
    """
    卷积编码器，将图片转换为不同 Facet 的特征

    Args:
        in_dim: 输入图片的维度，通常为 784 (28x28 灰度图), 3072 (32x32 RGB 图), 或 3136 (56x56 灰度图)

    See implementation in https://github.com/Zhiyuan1991/proVLAE/blob/master/model_ladder_pro_celbA.py for inspiration of architecture.
    """
    def __init__(self, in_dim: int, J_n_mixtures: int = 2, activation: str = "relu", add_resid_backbone: bool = False,
                 n_blocks_resid: int = 2, dropout_prob: float = 0., do_fc_batch_norm: bool = False):
        super(self.__class__, self).__init__()
        self.J_n_mixtures = J_n_mixtures
        self.in_dim = in_dim
        self.conv_backbone_0 = nn.ModuleList()  # "enc"
        self.conv_backbone_1 = nn.ModuleList()  # "enc"
        if J_n_mixtures == 3:
            self.conv_backbone_2 = nn.ModuleList()  # "enc"
        self.conv_rung_0 = nn.ModuleList()  # "qladder"
        self.conv_rung_1 = nn.ModuleList()  # "qladder"
        if J_n_mixtures == 3:
            self.conv_rung_2 = nn.ModuleList()  # "qladder"
        # self.mlp_rung = nn.ModuleList()  # "qladder"
        self.add_resid_backbone = add_resid_backbone
        self.n_blocks_resid = n_blocks_resid
        if add_resid_backbone:
            self.resid_conv_interm_0 = nn.ModuleList()
            self.resid_conv_interm_1 = nn.ModuleList()
            if J_n_mixtures == 3:
                self.resid_conv_interm_2 = nn.ModuleList()

        assert J_n_mixtures == 2 or J_n_mixtures == 3

        self.conv_backbone_out_sizes = [16, 8, 4, 2, 1]
        self.conv_rung_out_sizes = [8, 4, 2, 1, 1]
        in_channels, image_size = _image_spec(in_dim)

        self.conv_backbone_0.append(build_cnn_network(in_channels=in_channels,
                                                        out_channels=64,
                                                        transpose_conv=False,
                                                        kernel_size=4,
                                                        stride=2,
                                                        activation=activation))

        self.conv_backbone_1.append(build_cnn_network(in_channels=64,
                                                        out_channels=128,
                                                        transpose_conv=False,
                                                        kernel_size=4,
                                                        stride=2,
                                                        activation=activation))

        if J_n_mixtures == 3:
            self.conv_backbone_2.append(build_cnn_network(in_channels=128,
                                                        out_channels=256,
                                                        transpose_conv=False,
                                                        kernel_size=4,
                                                        stride=2,
                                                        activation=activation))


        self.conv_rung_0.append(build_cnn_network(in_channels=64,
                                                out_channels=64,
                                                transpose_conv=False,
                                                kernel_size=4,
                                                stride=2,
                                                activation=activation))

        self.conv_rung_0.append(build_cnn_network(in_channels=64,
                                                out_channels=64,
                                                transpose_conv=False,
                                                kernel_size=4,
                                                stride=1,
                                                activation=activation))


        self.conv_rung_1.append(build_cnn_network(in_channels=128,
                                                out_channels=128,
                                                transpose_conv=False,
                                                kernel_size=4,
                                                stride=2,
                                                activation=activation))

        self.conv_rung_1.append(build_cnn_network(in_channels=128,
                                                out_channels=256,
                                                transpose_conv=False,
                                                kernel_size=4,
                                                stride=2,
                                                activation=activation))


        if J_n_mixtures == 3:
            self.conv_rung_2.append(build_cnn_network(in_channels=256,
                                                out_channels=256,
                                                transpose_conv=False,
                                                kernel_size=4,
                                                stride=2,
                                                activation=activation))

            self.conv_rung_2.append(build_cnn_network(in_channels=256,
                                                    out_channels=512,
                                                    transpose_conv=False,
                                                    kernel_size=4,
                                                    stride=2,
                                                    activation=activation))

        # A 56x56 input reaches 13x13 and 3x3 feature maps in rung 0 and 1.
        # Preserve the existing dimensions for the legacy 28x28/32x32 paths.
        if image_size == 56:
            self.encoder_output_dims = [64 * 13 * 13, 256 * 3 * 3, 512]
        else:
            self.encoder_output_dims = [3136, 1024, 512]

        if add_resid_backbone:
            for i in range(n_blocks_resid):
                self.resid_conv_interm_0.append(ResidualConvBlock(n_channels=64, activation=activation))
                self.resid_conv_interm_1.append(ResidualConvBlock(n_channels=128, activation=activation))
                if J_n_mixtures == 3:
                    self.resid_conv_interm_2.append(ResidualConvBlock(n_channels=256, activation=activation))


    def forward(self, x):
        # print("forward start ---")
        rung_list = []
        b = x
        # backbone 0
        b = self.conv_backbone_0[0](b)
        if self.add_resid_backbone:
            for i in range(self.n_blocks_resid):
                b = self.resid_conv_interm_0[i](b)
        if self.do_progressive_training:
            b_aux = b * self.alpha_enc_fade_in_list[0]
        else:
            b_aux = b
        # rung 0
        r = self.conv_rung_0[0](b_aux)
        r = self.conv_rung_0[1](r)
        r = r.view(r.shape[0], -1)
        rung_list.append(r)
        # backbone 1
        b = self.conv_backbone_1[0](b)
        if self.add_resid_backbone:
            for i in range(self.n_blocks_resid):
                b = self.resid_conv_interm_1[i](b)
        if self.do_progressive_training:
            b_aux = b * self.alpha_enc_fade_in_list[1]
        else:
            b_aux = b
        # rung 1
        r = self.conv_rung_1[0](b_aux)
        r = self.conv_rung_1[1](r)
        r = r.view(r.shape[0], -1)
        rung_list.append(r)
        if self.J_n_mixtures == 3:
            # backbone 2
            b = self.conv_backbone_2[0](b)
            if self.add_resid_backbone:
                for i in range(self.n_blocks_resid):
                    b = self.resid_conv_interm_2[i](b)
            if self.do_progressive_training:
                b_aux = b * self.alpha_enc_fade_in_list[2]
            else:
                b_aux = b
            # rung 1
            r = self.conv_rung_2[0](b_aux)
            r = self.conv_rung_2[1](r)
            r = r.view(r.shape[0], -1)
            rung_list.append(r)

        return rung_list



class CONVvlaeDecoderCelebA(nn.Module):
    """
    卷积decoder，结合不同 Facet 的潜变量重建图片。
    facet两路拼接，通过卷积生成RGB，不规定语义分工。
    重建灵活，可以表达复杂的局部颜色。
    See implementation in https://github.com/Zhiyuan1991/proVLAE/blob/master/model_ladder_pro_celbA.py for inspiration of architecture.
    """
    def __init__(self, J_n_mixtures: int, in_dim: int, z_j_dim_list: List[int], activation: str = "relu",
                 add_resid_backbone: bool = False, n_blocks_resid: int = 2,
                 dropout_prob: float = 0., do_fc_batch_norm: bool = False):
        super(self.__class__, self).__init__()
        self.J_n_mixtures = J_n_mixtures
        self.z_j_dim_list = z_j_dim_list
        self.conv_backbone_0 = nn.ModuleList()  # "dec"
        self.conv_backbone_1 = nn.ModuleList()  # "dec"
        if J_n_mixtures == 3:
            self.conv_backbone_2 = nn.ModuleList()  # "dec"
        self.mlp_rung_0 = nn.ModuleList()  # "pladder"
        self.mlp_rung_1 = nn.ModuleList()  # "pladder"
        if J_n_mixtures == 3:
            self.mlp_rung_2 = nn.ModuleList()  # "pladder"
        self.add_resid_backbone = add_resid_backbone
        self.n_blocks_resid = n_blocks_resid
        if add_resid_backbone:
            self.resid_conv_interm_0 = nn.ModuleList()
            self.resid_conv_interm_1 = nn.ModuleList()
            if J_n_mixtures == 3:
                self.resid_conv_interm_2 = nn.ModuleList()

        self.conv_backbone_out_sizes = [16, 8, 4, 2, 1]
        self.conv_rung_out_sizes = [8, 4, 2, 1, 1]

        out_channels, image_size = _image_spec(in_dim)
        # The decoder doubles the rung-0 spatial size in its final layer.  The
        # 56x56 path therefore uses 28x28 and 14x14 rung feature maps.
        rung_0_size, rung_1_size, rung_2_size = (28, 14, 7) if image_size == 56 else (16, 8, 4)
        self.rung_0_size = rung_0_size
        self.rung_1_size = rung_1_size
        self.rung_2_size = rung_2_size

        # yes, this large!
        if J_n_mixtures == 3:
            self.mlp_rung_2.append(build_fc_network(layer_dims=[z_j_dim_list[2], rung_2_size * rung_2_size * 512], activation=activation, batch_norm=do_fc_batch_norm))

            self.conv_backbone_2.append(build_cnn_network(in_channels=512,
                                                        out_channels=512,  # different to below
                                                        transpose_conv=True,
                                                        kernel_size=4,
                                                        stride=2,
                                                        activation=activation))

            self.conv_backbone_2.append(build_cnn_network(in_channels=512,
                                                        out_channels=256,
                                                        transpose_conv=True,
                                                        kernel_size=3,  # changed kernel size to ensure dimensions match
                                                        stride=1,
                                                        activation=activation))

        # yes, this large!
        self.mlp_rung_1.append(build_fc_network(layer_dims=[z_j_dim_list[1], rung_1_size * rung_1_size * 256], activation=activation, batch_norm=do_fc_batch_norm))

        self.conv_backbone_1.append(build_cnn_network(in_channels=256 if self.J_n_mixtures == 2 else 512,
                                                    out_channels=128,
                                                    transpose_conv=True,
                                                    kernel_size=4,
                                                    stride=2,
                                                    activation=activation))

        self.conv_backbone_1.append(build_cnn_network(in_channels=128,
                                                    out_channels=64,
                                                    transpose_conv=True,
                                                    kernel_size=3,  # changed kernel size to ensure dimensions match
                                                    stride=1,
                                                    activation=activation))

        self.mlp_rung_0.append(build_fc_network(layer_dims=[z_j_dim_list[0], rung_0_size * rung_0_size * 64], activation=activation, batch_norm=do_fc_batch_norm))

        # option 1: last layer with regular building block
        self.conv_backbone_0.append(build_cnn_network(in_channels=128,  # since merged
                                                    out_channels=out_channels,
                                                    transpose_conv=True,
                                                    kernel_size=4,
                                                    stride=2,
                                                    activation=activation))

        # option 2: last layer unbounded with plain transpose convolution
        # is without weight norm
        # self.conv_backbone_0.append(nn.ConvTranspose2d(in_channels=128, out_channels=out_channels, kernel_size=4, stride=2, padding=1))

        # DO NOT COMMENT IN !!!!!!!!!!!!!!!!
        # self.conv_backbone_0.append(build_cnn_network(in_channels=64,
        #                                             out_channels=out_channels,
        #                                             transpose_conv=True,
        #                                             kernel_size=4,
        #                                             stride=2,
        #                                             activation=activation))
        # DO NOT COMMENT IN !!!!!!!!!!!!!!!!

        if add_resid_backbone:
            for i in range(n_blocks_resid):
                self.resid_conv_interm_0.append(ResidualConvBlock(n_channels=128, activation=activation))
                self.resid_conv_interm_1.append(ResidualConvBlock(n_channels=256 if self.J_n_mixtures == 2 else 512, activation=activation))
                if J_n_mixtures == 3:
                    self.resid_conv_interm_2.append(ResidualConvBlock(n_channels=512, activation=activation))


    def merge(self, r, upper_b, merge_type='cat', const=0.1):
        if merge_type == 'gated_add':
            m = const * r + upper_b
        elif merge_type == 'cat':
            m = torch.cat((r, upper_b), dim=1)
        return m

    # 拼接z0和z1
    def forward(self, z_sample_q_z_j_x_list: List[torch.tensor]):
        # j = 2
        if self.J_n_mixtures == 3:  # TODO capital J and lower-case j are inconsistent (one-off) -> are they?
            r = self.mlp_rung_2[0](z_sample_q_z_j_x_list[2]).view(-1, 512, self.rung_2_size, self.rung_2_size)
            if self.do_progressive_training:
                r_aux = r * self.alpha_dec_fade_in_list[2]
            else:
                r_aux = r
            b = r_aux
            if self.add_resid_backbone:
                for i in range(self.n_blocks_resid):
                    b = self.resid_conv_interm_2[i](b)
            b = self.conv_backbone_2[0](b)
            b = self.conv_backbone_2[1](b)
        # j = 1
        r = self.mlp_rung_1[0](z_sample_q_z_j_x_list[1]).view(-1, 256, self.rung_1_size, self.rung_1_size)
        if self.do_progressive_training:
            r_aux = r * self.alpha_dec_fade_in_list[1]
        else:
            r_aux = r
        if self.J_n_mixtures == 2:
            b = r_aux
        else:
            b = self.merge(r_aux, b)
        if self.add_resid_backbone:
            for i in range(self.n_blocks_resid):
                b = self.resid_conv_interm_1[i](b)
        b = self.conv_backbone_1[0](b)
        b = self.conv_backbone_1[1](b)
        # j = 0
        r = self.mlp_rung_0[0](z_sample_q_z_j_x_list[0]).view(-1, 64, self.rung_0_size, self.rung_0_size)
        if self.do_progressive_training:
            r_aux = r * self.alpha_dec_fade_in_list[0]
        else:
            r_aux = r
        b = self.merge(r_aux, b)
        if self.add_resid_backbone:
            for i in range(self.n_blocks_resid):
                b = self.resid_conv_interm_0[i](b)
        b = self.conv_backbone_0[0](b)
        # b = self.conv_backbone_0[1](b)

        return b

# 可选编码器，facet0决定标志的亮度和空间结构(灰度底图和局部空间饱和度掩码)，facet1只决定全局配色。
# 通过物理色彩公式确保颜色改动绝对不会影响画面亮度，并保证像素值有效

class GTSRBColorDecoder(nn.Module):
    """Decode sign structure from facet 0 and a global palette from facet 1."""

    def __init__(self, structure_dim, palette_dim, activation, do_fc_batch_norm):
        super().__init__()
        self.structure_rung = build_fc_network(
            layer_dims=[structure_dim, 128 * 8 * 8], activation=activation,
            batch_norm=do_fc_batch_norm,
        )
        self.structure_decoder = nn.Sequential(
            build_cnn_network(in_channels=128, out_channels=64, transpose_conv=True,
                              kernel_size=4, stride=2, activation=activation),
            nn.ConvTranspose2d(64, 2, kernel_size=4, stride=2, padding=1),  # 卷积解码器最后输出的通道数只有2，无法输出RGB色相
        )
        # The GMM is fitted after data-dependent initialization.
        self.palette_weights = nn.Parameter(torch.empty(2, palette_dim))
        nn.init.xavier_uniform_(self.palette_weights)

    def forward(self, latents):
        z_structure, z_palette = latents    # 模型把输入的潜变量列表解构成两路独立的输入，两条支路在生成中间特征时完全隔离、互不相通。z_structure - facet0 用于重建图像的结构信息，z_palette - facet1 用于生成全局调色板。
        structure = self.structure_rung(z_structure).reshape(-1, 128, 8, 8) # 将一维特征重塑为 [B, 128, 8, 8] 的卷积特征图
        red_delta, blue_delta = F.linear(z_palette, self.palette_weights).tanh().split(1, dim=1)    # 计算 red 和 blue 的全局偏置，并通过 tanh 限制在 [-1, 1] 范围内。使用形状为 [2, palette_dim] 的可学习权重矩阵，将颜色输入映射为每张图的两个全局偏移量（红、蓝）。
        if self.do_progressive_training:    # 渐进式训练淡入支持
            structure = structure * self.alpha_dec_fade_in_list[0]
            red_delta = red_delta * self.alpha_dec_fade_in_list[1]
            blue_delta = blue_delta * self.alpha_dec_fade_in_list[1]
        luma, saturation = self.structure_decoder(structure).sigmoid().split(1, dim=1)  # 生成空间明度（Luma）与饱和度（Saturation）

        # Restrict palette changes to the plane of constant RGB luma. 将调色板更改限制在恒定 RGB 亮度的平面上。
        green_delta = -(0.299 * red_delta + 0.114 * blue_delta) / 0.587 # 自动计算绿色偏移。强行引入了电视色彩空间（ITU-R BT.601）约束，确保色彩变化在明度上的净投影。Facet 1 无论怎么变，都不会改变加权亮度，从而保证了标志的黑白轮廓结构丝毫不被色彩改变所干扰。
        chroma = torch.cat((red_delta, green_delta, blue_delta), dim=1)[:, :, None, None]   # 计算绿色偏移并广播到全图
        # A common scale across RGB keeps the result in gamut without shifting luma. RGB 的常用比例可以在不改变亮度的情况下保持结果在色域内。
        gamut_limit = torch.where(
            chroma >= 0,
            (1 - luma) / chroma.clamp_min(1e-6),
            luma / (-chroma).clamp_min(1e-6),
        ).amin(dim=1, keepdim=True).clamp(max=1)
        return luma + chroma * gamut_limit * saturation
