import argparse
from collections import defaultdict

import numpy as np
import torch
import torch.distributions as D
import torchvision
from sklearn.neural_network import MLPClassifier
from torchvision import transforms

from datasets import Fast_3DShapes, Fast_MNIST, Fast_SVHN
from datasets_enrc import Fast_CMNIST, Fast_GTSRB, Fast_NRObjects, Fast_Stickfigures
from load_model import load_model_from_save_dict

# 用 sklearn 的一层 MLP 分类器预测标签，最后报告 test accuracy

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        nargs="+",
        required=True,
        help="One checkpoint, or one checkpoint for each independent MFCVAE run.",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--embedding_mode",
        choices=["sample", "mean"],
        default="sample",
        help="Use posterior samples (the Table 1 protocol) or posterior means.",
    )
    parser.add_argument("--max_iter", type=int, default=200)
    parser.add_argument("--classifier_seed", type=int, default=0)
    parser.add_argument(
        "--n_runs",
        type=int,
        default=3,
        help="Number of independent classification evaluations; Table 1 uses 3.",
    )
    return parser.parse_args()

# 根据已经保存到模型里的 run_args.dataset决定使用哪个数据集
def make_loaders(args, device):
    """data preparation"""
    if args.dataset == "fast_mnist":
        train_data = Fast_MNIST("./data", train=True, download=True, device=device)
        test_data = Fast_MNIST("./data", train=False, download=True, device=device)
        train_data.targets = train_data.targets.unsqueeze(1)
        test_data.targets = test_data.targets.unsqueeze(1)
    elif args.dataset == "fast_svhn":
        train_data = Fast_SVHN("./data", split="train", download=True, device=device)
        test_data = Fast_SVHN("./data", split="test", download=True, device=device)
        train_data.labels = train_data.labels.unsqueeze(1)  # 增加一个纬度，后面统一处理多个label
        test_data.labels = test_data.labels.unsqueeze(1)
    elif args.dataset == "fast_3dshapes":
        train_data = Fast_3DShapes(
            train=True,
            device=device,
            train_frac=args.threedshapes_train_frac,
            factors_variation_dict=args.factors_variation_dict,
            factors_label_list=args.factors_label_list,
            seed=args.seed,
            # 使用模型训练时的参数。保证eval使用的配置和模型训练时对应
        )
        test_data = Fast_3DShapes(
            train=False,
            device=device,
            train_frac=args.threedshapes_train_frac,
            factors_variation_dict=args.factors_variation_dict,
            factors_label_list=args.factors_label_list,
            seed=args.seed,
        )
    elif args.dataset == "fast_cmnist":
        # ENRC paired-digit MNIST：参数与 load_model.py 中 fast_cmnist 分支保持一致，
        # 保证评测数据和训练时用的是同一份数据与划分。
        # 注意：labels 已经是 (N, 2)（第 0 列左侧数字，第 1 列右侧数字），不要再 unsqueeze。
        target_size = getattr(args, "cmnist_image_size", 56)
        train_frac = getattr(args, "cmnist_train_frac", 5 / 6)
        seed = getattr(args, "seed", 42)
        train_data = Fast_CMNIST(
            train=True, target_size=target_size, train_frac=train_frac, seed=seed, device=device
        )
        test_data = Fast_CMNIST(
            train=False, target_size=target_size, train_frac=train_frac, seed=seed, device=device
        )
    elif args.dataset == "fast_gtsrb":
        data_kwargs = dict(
            root=getattr(args, "gtsrb_root", "data/enrc_data/gtsrb"),
            train_frac=getattr(args, "gtsrb_train_frac", 0.8),
            ROI=getattr(args, "ROI", False),
            seed=getattr(args, "seed", 42),
            device=device,
        )
        train_data = Fast_GTSRB(train=True, **data_kwargs)
        test_data = Fast_GTSRB(train=False, **data_kwargs)
    elif args.dataset == "fast_nr_objects":
        data_kwargs = dict(
            root=getattr(args, "nr_objects_root", "data/enrc_data/nr_objects"),
            train_frac=getattr(args, "nr_objects_train_frac", 0.8),
            seed=getattr(args, "seed", 42),
            device=device,
            factors_label_list=args.factors_label_list,
        )
        train_data = Fast_NRObjects(train=True, **data_kwargs)
        test_data = Fast_NRObjects(train=False, **data_kwargs)
    elif args.dataset == "fast_stickfigures":
        data_kwargs = dict(
            data_file=getattr(args, "stickfigures_file", "data/enrc_data/stickfigures/stickfigures_3sub.data"),
            train_frac=getattr(args, "stickfigures_train_frac", 0.8),
            seed=getattr(args, "seed", 42),
            device=device,
        )
        train_data = Fast_Stickfigures(train=True, **data_kwargs)
        test_data = Fast_Stickfigures(train=False, **data_kwargs)
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    # 创建DataLoader，把数据分成batch
    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=args.eval_batch_size, shuffle=False, num_workers=0   # shuffle=False不打乱数据顺序，要保证 embeddings 和 labels 顺序严格对应
    )
    test_loader = torch.utils.data.DataLoader(
        test_data, batch_size=args.eval_batch_size, shuffle=False, num_workers=0
    )
    return train_loader, test_loader


@torch.no_grad()
def collect_embeddings(model, loader, embedding_mode, run_args):
    """
    提取隐表示
    把所有输入图片转换成 MFCVAE 的 latent representations。输入所有图片->mfcvae encoder->得到z1z2并保存
    """
    model.eval()    # evaluation mode
    z_parts, y_parts = [[] for _ in range(model.J_n_mixtures)], []

    for x, y in loader:
        if run_args.model_type in ["fc_shared", "fc_per_facet_enc_shared_dec", "fc_vlae"]:
            x = x.view(x.size(0), -1).float()
            # FC全连接模型需要把图片flatten展平
        elif run_args.model_type in ["conv_vlae"]:
            x = x.float()
            # 卷积网络不能flatten

        mu_list, log_var_list = model.encode(x)
        if embedding_mode == "mean":
            batch_z_list = mu_list  #zj = uj
        else:
            batch_z_list = [
                D.Independent(
                    D.Normal(loc=mu_list[j], scale=torch.sqrt(torch.exp(log_var_list[j]))),
                    1,
                ).sample()
                for j in range(model.J_n_mixtures)
            ]

        for j, z_j in enumerate(batch_z_list):
            z_parts[j].append(z_j.detach().cpu().numpy())   # z_parts[0] = 所有样本的 z1 z_parts[1] = 所有样本的 z2
        y_parts.append(y.detach().cpu().numpy())    # 保存真实标签（shape / floor_hue）

    z_list = [np.concatenate(parts, axis=0) for parts in z_parts]   # 拼接所有batch
    z_all = np.concatenate(z_list, axis=1)  # 把所有zj拼接成一个大的z（z = [z1,z2]）
    labels = np.concatenate(y_parts, axis=0)
    if labels.ndim == 1:
        labels = labels[:, None]
    return z_list, z_all, labels.astype(int)


def fit_and_score(x_train, y_train, x_test, y_test, max_iter, seed):
    """
    训练监督分类器并打分
    真正使用 MLPClassifier多层感知机分类器
    """
    clf = MLPClassifier(
        hidden_layer_sizes=(100,),
        activation="relu",
        max_iter=max_iter,
        random_state=seed,
    )
    clf.fit(x_train, y_train)   # 训练
    return clf.score(x_test, y_test)    # 测试 （accuracy = 正确预测数量/测试样本数量）


def set_run_seed(seed):
    """Make the posterior samples and sklearn classifier reproducible per run."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# mfcvae的 progressive training渐进式训练
def initialize_eval_progressive_state(model, run_args):
    if not getattr(model, "do_progressive_training", False):
        return

    final_eval_epoch = sum(run_args.n_epochs_per_progressive_step) - 1  # 计算最终epoch
    alpha_enc, alpha_dec, gamma_kl_z, gamma_kl_c = model.compute_progressive_training_coefficients(
        final_eval_epoch, 0
    )   # 重新计算alpha_enc, alpha_dec, gamma_kl_z, gamma_kl_c, 最终恢复模型在最终progressive training阶段的状态
    # 重要。否则eval时可能处于错误 progressive-training coefficient 状态
    model.alpha_enc_fade_in_list = alpha_enc
    model.alpha_dec_fade_in_list = alpha_dec
    model.gamma_kl_z_list = gamma_kl_z
    model.gamma_kl_c_list = gamma_kl_c
    model.encoder.alpha_enc_fade_in_list = alpha_enc
    model.decoder.alpha_dec_fade_in_list = alpha_dec


def evaluate_run(model, run_args, cli_args, train_loader, test_loader, run_seed):
    set_run_seed(run_seed)
    z_train_list, z_train_all, y_train = collect_embeddings(
        model, train_loader, cli_args.embedding_mode, run_args
    )
    z_test_list, z_test_all, y_test = collect_embeddings(
        model, test_loader, cli_args.embedding_mode, run_args
    )

    x_train_by_name = {f"z{j + 1}": z_train for j, z_train in enumerate(z_train_list)}
    x_test_by_name = {f"z{j + 1}": z_test for j, z_test in enumerate(z_test_list)}
    x_train_by_name["z"] = z_train_all
    x_test_by_name["z"] = z_test_all

    scores = {}
    for emb_name in [f"z{j + 1}" for j in range(model.J_n_mixtures)] + ["z"]:
        for label_idx in range(y_train.shape[1]):
            scores[emb_name, label_idx] = fit_and_score(
                x_train_by_name[emb_name],
                y_train[:, label_idx],
                x_test_by_name[emb_name],
                y_test[:, label_idx],
                cli_args.max_iter,
                run_seed,
            )
    return scores


def main():
    cli_args = parse_args()
    if cli_args.n_runs < 2:
        raise ValueError("--n_runs must be at least 2 to calculate a sample standard deviation.")
    if len(cli_args.model_path) not in (1, cli_args.n_runs):
        raise ValueError("Provide one checkpoint to evaluate repeatedly, or exactly --n_runs checkpoints.")

    all_scores = defaultdict(list)
    label_names = None
    reference_dataset = None
    for run_idx in range(cli_args.n_runs):
        model_path = cli_args.model_path[run_idx] if len(cli_args.model_path) > 1 else cli_args.model_path[0]
        model, run_args = load_model_from_save_dict(model_path, map_location=cli_args.device)
        if run_args.dataset in ("fast_3dshapes", "fast_nr_objects"):
            run_label_names = list(run_args.factors_label_list)
        elif run_args.dataset == "fast_cmnist":
            run_label_names = ["left digit", "right digit"]
        elif run_args.dataset == "fast_gtsrb":
            run_label_names = ["type", "color"]
        elif run_args.dataset == "fast_stickfigures":
            run_label_names = list(Fast_Stickfigures.FACTOR_NAMES)
        else:
            run_label_names = ["digit_class"]
        if reference_dataset is None:
            reference_dataset = run_args.dataset
            label_names = run_label_names
        elif run_args.dataset != reference_dataset or run_label_names != label_names:
            raise ValueError("All checkpoints must use the same dataset and label order.")

        model = model.to(cli_args.device)
        model.eval()
        initialize_eval_progressive_state(model, run_args)
        train_loader, test_loader = make_loaders(run_args, cli_args.device)

        run_seed = cli_args.classifier_seed + run_idx
        print(f"Run {run_idx + 1}/{cli_args.n_runs}: {model_path} (seed={run_seed})")
        run_scores = evaluate_run(model, run_args, cli_args, train_loader, test_loader, run_seed)
        for key, score in run_scores.items():
            all_scores[key].append(score)

    print("\nSupervised classification test accuracy (mean (sample std), %)")
    print("embedding," + ",".join(label_names))
    for emb_name in [f"z{j + 1}" for j in range(model.J_n_mixtures)] + ["z"]:
        values = []
        for label_idx in range(len(label_names)):
            scores = np.asarray(all_scores[emb_name, label_idx])
            values.append(f"{100.0 * scores.mean():.2f} ({100.0 * scores.std(ddof=1):.2f})")
        print(emb_name + "," + ",".join(values))


if __name__ == "__main__":
    main()

# todo: 需要训练3个独立的模型，用3个改seed模型各跑一次。
# todo: collect_embeddings()的采样过程
# todo: 模型内部实现细节
