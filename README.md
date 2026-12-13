# Multi-Facet Clustering Variational Autoencoders

  **[Installation](#installation)**
| **[Contents](#contents)**
| **[Reproducing main results](#reproducing)**
| **[Training](#training)**
| **[Evaluation](#evaluation)**
| **[Pre-trained Models](#pre-trained)**
| **[Results](#results)**
| **[Contributing](#contributing)**
| **[Citation](#citation)**

[![arXiv](https://img.shields.io/badge/arXiv-2106.02584-b31b1b.svg)](https://arxiv.org/abs/2106.05241)
[![Python 3.7](https://img.shields.io/badge/python-3.7-blue.svg)](https://www.python.org/downloads/release/python-370/)
[![Pytorch](https://img.shields.io/badge/PyTorch-1.7-red.svg)](https://shields.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](https://opensource.org/licenses/MIT)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-success)](https://GitHub.com/Naereen/StrapDown.js/graphs/commit-activity)


![Intuition figure](graphics/intuition.jpg)

This repository is the official implementation of 
**[Multi-Facet Clustering Variational Autoencoders (MFCVAE)](https://arxiv.org/abs/2106.05241)**. 

MFCVAE is a principled, probabilistic clustering model which finds multiple partitions of data
simultaneously through its multiple Mixtures-of-Gaussians (MoG) prior.
Our model lies in the framework of variational autoencoders, and is 
trained fully unsupervised. 

MFCVAE discovers a disentangled multi-facet structure in an exploratory setting,
allows to compose representations of inputs in the latent space, 
perform generative classification, and generate diverse, synthetic samples.  

The MFCVAE model is implemented with the *PyTorch Distributions* package, 
the training script and other network related operations are using *PyTorch*. 

**[Click here for the paper](https://arxiv.org/abs/2106.05241)**.

**[Click here for training runs reproducing our main results (Weights&Biases)](https://wandb.ai/clustering/mfcvae)**.

## 可选的多视图编码前端（CMNIST 对照实验）

“编码器”（encoder）把图片转换成数字特征，模型再利用这些特征进行聚类和重建。
这里新增的“多视图前端”，就是在编码器之前为同一张图片准备几个略有不同的版本，
让编码器综合观察它们，而不是只看一次原图。

这个功能默认关闭。旧配置或旧模型文件没有新增字段时，也会自动使用原版路径。
打开后，每张图片生成三个视图：

1. 原图：保留全部原始信息。
2. 亮度/对比度混合图：轻微调整亮度和对比度，再与它自己的原图混合。
3. 模糊混合图：用周围 3×3 个像素的平均值轻微模糊，再与它自己的原图混合。

混合公式为 `混合图 = multiview_mix_weight × 原图 + (1 - multiview_mix_weight) × 增强图`。
默认比例 0.7 表示保留 70% 原图、加入 30% 增强图；不会混入其他样本。

三个视图拼成一个更大的批次，通过同一个编码器，共享网络参数。
编码器为每个 facet（聚类角度，例如“左边数字”和“右边数字”）分别输出特征；
再对同一样本的三个视图特征取平均，送入原来的均值和方差预测层。
这里没有强制指定哪个视图对应哪个 facet，也不保证模型自动学会左右分工。

**重建的标准答案始终是原图。** 解码器、混合高斯聚类先验和原来的训练损失均沿用原实现。
本次只借鉴 DDMC 的多视图思路，没有接入完整 DDMC 的额外 VAE 或独立性、聚类损失。

使用相同配置和随机种子比较：

```bash
# 原版：关闭前端
python train.py --config_args_path configs/enrc_cmnist.yml --seed 0 --multiview_enabled false
# 多视图版本：开启前端
python train.py --config_args_path configs/enrc_cmnist.yml --seed 0 --multiview_enabled true
```

全连接版本把路径替换为 `configs/enrc_cmnist_fc.yml` 即可。
命令行明确填写的多视图选项优先于 YAML 和 W&B 实验配置。也可以直接编辑 YAML：

```yaml
multiview_enabled: true # 总开关：false 为原版，true 为多视图
multiview_mix_weight: 0.7 # 混合图里原图的比例；越大，增强越弱
multiview_brightness: 0.15 # 亮度变化强度
multiview_contrast: 0.15 # 对比度变化强度
```

比例与两种强度都应在 `[0, 1]` 内，由配置固定，不参与学习。
`multiview_mix_weight: 1` 会直接走原图单视图路径。
默认强度 0.15 表示训练时每张图独立抽取 0.85～1.15 的亮度和对比度系数。
评估时不再随机抽取：亮度系数固定为 1.15，对比度系数固定为 0.85，模糊也固定，
因此同一模型在评估模式下对同一输入的编码结果可以重复得到。

前端不裁剪、不翻转、不旋转、不改变色相，以保留 CMNIST 左右数字的位置和含义。
输入像素应已缩放到 `[0, 1]`，可以是 `[图片数, 通道数, 高, 宽]`，
也可以是拉平的 `[图片数, 像素值总数]`；目前支持方形灰度图和 RGB 彩色图。

功能统一接在 `MFCVAE.encode()`，所以 GMM（高斯混合模型）初始化、训练和评估都经过该入口。
开关与增强强度随模型配置一起保存，`load_model_from_save_dict()` 会恢复它们。
没有新增可学习参数，但编码器每批处理的图片数变为三倍，会增加计算量和中间结果的显存占用。
显存不足时，需要在配置里减小训练批大小 `batch_size` 或评估批大小 `eval_batch_size`。
比较效果时应使用相同数据划分和多个相同随机种子，同时查看聚类指标和重建质量。

## Installation

### Anaconda environment

Let us first set up a new, empty anaconda environment `mfcvae` as 

```
conda create -n mfcvae
```

Next, we activate `mfcvae`: 

```
conda activate mfcvae
```

Note that throughout this README, we will assume that the environment `mfcvae` is activated.

We install pip as

```
conda install pip
```

Then, we install all dependencies of our code from the `requirements.txt` as  

```
pip install -r requirements.txt 
```

*(Optional):* As an alternative way to install your conda environment, 
we also provide our `environment.yml`. 
We note that this sometimes causes
dependency problems, especially when used in operating systems other than Linux. 
You can use it to create your conda environment in a single step as

```setup
conda env create -f environment.yml
```
  
and activate it afterwards as

```
conda activate mfcvae
```

### Datasets

This implementation allows training and evaluating MFCVAE on three datasets: [MNIST](http://yann.lecun.com/exdb/mnist/), [3DShapes](https://github.com/deepmind/3d-shapes), and [SVHN](https://github.com/deepmind/3d-shapes).
MNIST and SVHN will be automatically downloaded into the folder `data/` when running `train.py` for the first time.
For 3DShapes, you must download the file `3dshapes.h5` from [this link](https://console.cloud.google.com/storage/browser/3d-shapes;tab=objects?prefix=&forceOnObjectsSortingFiltering=false) 
(see [the 3DShapes repository](https://github.com/deepmind/3d-shapes) for further instructions) 
and put this file into a directory `data/Fast_3DShapes/raw/`.

### Weights&Biases

To visualise and log our experimental results, we use [`wandb`](https://wandb.ai/) as a dependency.
`wandb` is a logger (just like Tensorboard) which stores all information of a run (hyperparameter configs, experimental results, gradients, losses, ...) on a server that can be accessed via a website.

To use `wandb`, one needs to set up an account [here](https://wandb.ai/home). 
Further, one has to create a team with a `team_name` (for academics, creating a team is free, see [this link](https://wandb.ai/site/academic)) 
and within that team a project with a `project_name`. 
Your account also comes with a `login_key` (or API key), which you can find under your account (top-right) when logged in -> 
settings -> API key. The login key is a hash of >10 characters. 
You can collaborate with others by working on the same `wandb` project, but using 
different login keys. 
You can use `'user1'` or `'user2'` as values for the command line argument `--user` 
in `train.py` to choose the stored `login_key_1` or `login_key_2` in `configs/wandb.yml`, respectively (see below).

To use your `wandb` details within this project, change `configs/wandb.yml` as follows:

First, define the login/API key:
```python
login_key_1: <your-api-key>  # referring to API key of 'user1', for example 'c83202x.........'
```
and (optionally)
```python
login_key_2: <your-api-key>  # referring to API key of 'user2'
```

Then define the team name and project name:

```python
team_name: <your-team-name>  # e.g. 'clustering'
project_name: <your-project-name>  # e.g. 'mfcvae'
```

After setting these, you will now be able to do the following:

1. Perform single runs by executing `train.py`, 
2. Start or attach sweeps by running `start_sweep.py` or `attach_sweep.py`,
with results logged on `wandb`. 

## Contents

The following table gives an overview on the main contents (files and directories) of this repository: 

| File or Directory      | Description |
| ----------- | ----------- |
| `configs/`      | Contains several `.yaml` files, one per dataset (configuration), specifying the hyperparameters of each reported run.  |
| `data/`   | Directory where data is downloaded to and stored.        |
| `graphics/`   | Directory for figures in this README.        |
| `new_trained_models/`   | Directory for storing any newly trained models.        |
| `pretrained_models/`   | Directory for storing pretrained models.        |
| `results/`   | Directory for storing results.        |
| `shell_scripts/`   | Directory where all shell scripts for reproducing our main results in the paper are stored.        |
| `wandb/`   | `wandb` directory where individual runs are stored.        |
| `start_sweep.py`, `attach_sweep.py`   | Scripts for starting a sweep (e.g. over random seeds) and attaching further machines to a sweep.        |
| `mfcvae.py`, `conv_vlae.py`, `models_fc.py`   | Files implementing MFCVAE, as well as several sub-modules of its architecture.        |
| `datasets.py`   | Implementing dataset classes. Note that all datasets are implemented so that they are stored right on GPU during training to reduce training time. We provide a customised Dataset class for 3DShapes, and for the most part resemble the torchvision Dataset class for MNIST and SVHN.       |
| `environment.yml`   | yaml file for setting up the Anaconda evnironment.         |
| `eval_compositionality.py`, `eval_sample_generation.py`, `eval_top10_cluster_examples.py`   | Scripts to produce the plots in the experiments section of our paper.        |
| `load_model.py`   | Script to load the MFCVAE model from a .pt and args serialized files.        |
| `plot_intuition.py`   | Implementation of Figure 1 in our paper.        |
| `plotting.py`   | Functions to create various plots.        |
| `train.py`   | Training script for MFCVAE (main script used for training a model).        |
| `utils.py`   | Miscellaneous functions.         |

We use `wandb` for *logging* the following results and information (note that many of these are logged for train and test data): 
* Gradients of loss function w.r.t. all parameters of the model (figure)
* All components of the 5-term loss function and overall loss (scalar)
* Sample generation plots, one per facet (figure)
* Input examples assigned to clusters, one per facet (figure)
* Input examples and corresponding reconstructions, one per facet (figure)
* Confusion matrix, one per label (figure)
* pi parameters of p(c_j), bar chart, one per facet (figure)
* Number of input examples assigned per cluster, rug plot, one per facet (figure)
* Unsupervised clustering accuracy, 1) plain, one per facet 2) weighted (by class frequency), one per facet 3) mean and 4) maximum over labels and facets (scalar)
* Number of clusters with at least one input example assigned, one per facet (scalar) 

## Reproducing main results

### Main results on Weights&Biases

The main results in this paper, including the most important figures, 
were logged using `wandb`. We make our final runs, which have the exact same
configurations as reported in our main paper, public, and they can be viewed
under the following link: **[https://wandb.ai/clustering/mfcvae](https://wandb.ai/clustering/mfcvae)**.

In the following, we show how to reproduce these 'main results', and
provide 3 ways with increasing computational requirements:
1. Reproducing our plots with provided pretrained models, 
2. rerunning a single run on each dataset, 
3. and running 10 runs per dataset with different random seeds.  

### Reproduce results using pretrained models

In `pretrained_models/`, 
we provide trained models of a specific run with the hyperparameters detailed
in our paper and provided as `.yaml` files in the repository `configs/`.
To retrieve all plots in our main paper, run the corresponding evaluation shell 
script `eval_<dataset>.sh` in `shell_scripts` with these
pretrained models for the dataset of your choice: 

```
./eval_<dataset>.sh  # e.g. ./eval_mnist.sh
```

Note that this assumes you have execute permissions on this file (do e.g. `chmod 777 eval_mnist.sh`
first if you need to set these permissions).

The pretrained models used here can itself be produced using the second way described next.

### Reproduce results by training a model 

To train a model with a certain random seed from scratch using the hyperparameter configurations 
detailed in our paper and provided as `.yaml` files in the repository `configs/`, we provide 
another 4 shell scripts. These are named `run_<dataset>.sh`, and can be run as:  

```
./run_<dataset>.sh  # e.g. ./run_mnist.sh
```

Note that this will start a run, and on the command line output, a link to the run on the 
`wandb` server will be shown. Copy this link and paste it into your browser to see
further logs of this run (as detailed above). Note that these are different to the plots and 
logs produced by the `eval_<dataset>.sh` scripts.

Once training has completed, your model will be saved as a file `save_dict.pt` in the `wandb` directory in the folder `wandb/` of that run.
Alternatively, you can download it from the run page -> Files (left-hand side) -> download `save_dict.pt`.
Then, to get all result figures (input examples, generations, compositionality), store the model in the folder
`new_trained_models/` and adapt the `eval_<dataset>.sh` to use the correct path (or use the `eval_<dataset>.py` scripts directly).

### ENRC GTSRB subset

`configs/enrc_gtsrb.yml` trains two facets on the 6,720 images in
`data/enrc_data/gtsrb/train/{00004,00009,00035,00038}`. Type labels are
speed limit 70, no passing, ahead only, and keep right (4 clusters); color
labels are red and blue (2 clusters). The four type classes determine their
colors in this subset, so the two ground-truth labels are correlated.

Each image is available as an original PPM (Netpbm RGB pixmap) and a
contrast-enhanced PNG with the same stem. `Fast_GTSRB` counts each stem once,
prefers PNG, converts it to 32×32 RGB values in `[0,1]`, and caches the result.
The train/test split is seeded and stratified by class at the 30-frame track
level, so adjacent frames cannot appear in both splits. This is a new split
within the supplied training subset; no separate official test files are used.

Optional sign cropping is controlled by `ROI: true` / `ROI: false` in
`configs/enrc_gtsrb.yml`, or by `--ROI true` / `--ROI false` on the training
command line (the command-line value takes precedence). The default is false.
For example:

```bash
python train.py --config_args_path configs/enrc_gtsrb.yml --ROI true
```

With ROI enabled, each class directory must contain its official
`GT-xxxxx.csv`, with `Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2;ClassId`
columns. Images are matched by filename stem, so `.ppm` annotations also match
the preferred `.png` images. Coordinates are scaled independently from the CSV
width/height to the actual image width/height, rounded outward, cropped, then
resized to 32x32 using the existing bilinear interpolation. The annotated
bottom-right pixel is included. No additional margin or padding is applied.
Missing or invalid annotations raise an error rather than silently skipping
cropping. Cropped data uses a separate cache keyed by the CSV contents; the
uncropped cache and track split are preserved. Saved checkpoints record `ROI`,
and model loading, clustering evaluation, and reconstruction/example plots
automatically reuse it. Older checkpoints without `ROI` use uncropped data.

Submit the three-seed training array with
`sbatch run_ENRCgtsrb_3seed.sh`. To evaluate checkpoints, set
`SEED0_PATH`, `SEED1_PATH`, and `SEED2_PATH` to their `save_dict.pt` files and
submit `sbatch evaluate_gtsrb_cluster_accuracy_3seed.sh`.
Evaluation writes Hungarian-matched type/color accuracy, contingency tables,
latent centers, and a decoded RGB atlas. For input/reconstruction pairs, run
`PYTHONPATH=$PWD:$PWD/evaluation python evaluation/visualize_gtsrb_reconstructions.py --model_path PATH`.

### ENRC Stickfigures: two posture labels

`configs/enrc_stickfigures.yml` trains two facets (3 clusters each) for
`upper_body` and `lower_body`. `Fast_Stickfigures` reads columns 0 and 1 of
`stickfigures_3sub.data` as labels, ignores the unknown third metadata column,
and reshapes columns 3–402 into 20×20 grayscale images scaled by 1/255.
The existing `fc_vlae` architecture is used; `train/id_*.png` is not read.

Like GTSRB, preprocessing is cached and splitting uses a local seeded RNG.
Stickfigures has no track IDs: the split is stratified within each of the nine
upper/lower posture combinations (80 train + 20 test per combination by default).
The new source-specific cache ends in `.upper_lower_v1.pt`, checks the source
content hash, and never reads the legacy three-label cache. Set
`force_reprocess=True` on the dataset to rebuild it explicitly.
Training, checkpoint loading and evaluation all honor `stickfigures_file` and
`stickfigures_train_frac`. Run `python train.py --config_args_path configs/enrc_stickfigures.yml`.
The split differs from earlier versions; retrain for comparable evaluation.
Old three-facet checkpoints do not become two-facet models by changing this config.

Evaluate with `evaluation/evaluate_stickfigures_cluster_accuracy.py` using
`--model_path PATH --results_dir results/ENRC/stickfigures --output_prefix seed0`.
Set `PYTHONPATH=$PWD:$PWD/evaluation` when running from the repository root.
The optional `--data_file PATH` overrides the checkpoint's source file during
both model loading and inference. The script reports Hungarian-matched posture
accuracy, contingency tables, cluster sizes/purities, latent centers, and a 3×3
decoded grayscale atlas. Because both facets have three clusters, it selects
the one-to-one facet-to-posture assignment with maximum total accuracy.
Both facet assignment and cluster-label matching use the evaluation split.
For the three-seed Slurm array, export `SEED0_PATH`, `SEED1_PATH`, and
`SEED2_PATH`, then submit
`sbatch evaluate_stickfigures_cluster_accuracy_3seed.sh`.

### Reproduce results by running a seed sweep 

As we argue in the paper, stability is crucial in deep clustering, and one way to test it 
is by doing a "sweep", i.e. 10 runs, with different random seeds for initialisation.
To do so, use the scripts `sweep_seed_<dataset>.sh` as follows: 

```
./sweep_seed_<dataset>.sh  # e.g. ./sweep_seed_mnist.sh
```

On your command line output, in addition to the run link, you will see a sweep link that you can 
open to check the sweep's runs and their logs. If you have multiple machines at hand, you can "attach"
them to this sweep. This means that they will grab the next seed value, and train a model from scratch, 
until all 10 models are trained. To do so, use the `attach_sweep.py` script with the `--config_args_path`
argument corresponding to your dataset. For example, if you started the sweep for MNIST and it has
sweep ID `chvie4r1` (which you can find on the info page on `wandb`), execute: 

```
python3 attach_sweep.py --sweep_id chvie4r1 --config_args_path "configs/mnist.yaml"
```

As before, you can subsequently pick one or all of the runs in this sweep, get the model, 
and post-process the evaluation plots.  

## Training

To train a model, use the `train.py` script. First, go to the repository folder: 

```
cd <path-to-repository>/mfcvae/
```

Then, call the train script as

```
python train.py --<arg1> <value1> ...
```

One can change a long list of configurations, 
e.g. what dataset to train on, which device to use, which value of J to pick, ... .
We refer to the `train.py` script and the `help` descriptions for details on how to 
use these arguments in detail. 
In particular, we would like to point out that our implementation of  MFCVAE 
can be used as a single-facet clustering model by setting `--J_n_mixtures` in 
`train.py` to `1`.

Also, we refer to the scripts `start_sweep.py` and `attach_sweep.py` as used above
to run hyperparameter sweeps.

## Evaluation

To evaluate a trained model, we refer to two ways (see also notes on reproducing results above): 

1. Use the `wandb` interface on the corresponding run link, where we log
    a long list of metrics and plots, including loss (components), accuracies, 
    confusion matrices, reconstruction plots, number of clusters during training in each facet, etc..
2. To produce the plots in our paper, one can use the python scripts `eval_<plot_type>.py` or the corresponding `eval_<dataset>.sh`
    shell scripts.

## Pre-trained Models

In `pretrained_models/`, 
we provide trained models of a specific run with the hyperparameters detailed
in our paper and provided as `.yaml` files in the repository `configs/`.
To evaluate the pretrained models, we refer to the section *Reproduce results using pretrained models* above.

## Results

We briefly illustrate key results from our experiments. 
For details we refer to [our paper](https://arxiv.org/abs/2106.05241).  

### Discovering multi-facet structure

![Input examples figure](graphics/input_examples.jpg)

### Compositionality of latent facets

![Compositionality figure](graphics/compositionality.jpg)

### Generative, unsupervised classification

| | MNIST  | 3DShapes <br /> (configuration 1) |  3DShapes <br /> (configuration 2) |  SVHN |
| ------------------ |---------------- | -------------- | ------------ |  ------ |
| MFCVAE (J=2) | 92.02% &pm; 3.02% | floor colour: 99.46% &pm; 1.10% <br /> object shape: 88.47% &pm; 1.82% | wall colour: 100.00% &pm; 0.00% <br /> object shape: 90.05% &pm; 2.65% |  56.25% &pm; 0.88%  |

### Diversity of generated samples

![Sample_generation_figure](graphics/sample_generation.jpg)


## Contributing

We welcome extensions of this repository, for example to new datasets and tasks!
Please leave us an us issue if you have any questions, find bugs or would like to 
work with us!

## Citation

If this code is useful to your work, please cite [our paper](https://arxiv.org/abs/2106.05241) as follows: 

```
@misc{falck2021multifacet,
  title={Multi-Facet Clustering Variational Autoencoders}, 
  author={Fabian Falck and Haoting Zhang and Matthew Willetts and George Nicholson and Christopher Yau and Christopher C Holmes},
  year={2021},
  eprint={2106.05241},
  archivePrefix={arXiv},
  primaryClass={stat.ML}
} 
```

