import os
import math
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


from common.abstract_recommender import GeneralRecommender
from utils.utils import build_knn_neighbourhood, get_dense_laplacian


# ======================================================================
# 特征分布可视化（沿用旧版画法：上 t-SNE 散点，下角度密度）
# ======================================================================
def reduce_to_2d(feat, method='tsne', random_state=42):
    if method == 'tsne':
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, perplexity=30, init='pca',
                       learning_rate='auto', random_state=random_state)
    else:
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=2)
    emb = reducer.fit_transform(feat)
    emb = emb - emb.mean(axis=0, keepdims=True)
    emb = emb / (np.abs(emb).max() + 1e-8)
    return emb


def angle_density(points_2d, n_grid=400):
    from scipy.stats import gaussian_kde
    angles = np.arctan2(points_2d[:, 1], points_2d[:, 0])
    grid = np.linspace(-np.pi, np.pi, n_grid)
    return grid, gaussian_kde(angles)(grid)


def plot_representation_distribution(features, titles, save_path=None, method='tsne'):
    """
    features: list of numpy arrays, each shape [N, D]
    titles:   list of subplot titles
    """
    import matplotlib
    matplotlib.use('Agg')                      # 服务器无显示环境也能保存
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'DejaVu Serif'
    plt.rcParams['axes.unicode_minus'] = False

    n = len(features)
    fig = plt.figure(figsize=(5 * n, 5.4))
    gs = fig.add_gridspec(2, n, height_ratios=[3.2, 1.2], hspace=0.45, wspace=0.30)

    colors = ['#6FA8DC', '#F4A261', '#8AB17D']   # MLLM 蓝 / Visual 橙 / Textual 绿
    colors = [colors[i % len(colors)] for i in range(n)]
    method_name = 't-SNE' if method == 'tsne' else method.upper()

    for i, (feat, title, color) in enumerate(zip(features, titles, colors)):
        print(f'[VIS] reducing "{title}" {feat.shape} with {method_name} ...')
        emb2d = reduce_to_2d(feat, method=method)

        # -------- Upper scatter --------
        ax1 = fig.add_subplot(gs[0, i])
        ax1.scatter(emb2d[:, 0], emb2d[:, 1], s=18, c=color,
                    edgecolors='white', linewidths=0.5)
        ax1.set_title(title, fontsize=18, pad=8)
        ax1.set_xlabel(f'{method.upper()} dim 1', fontsize=13)
        if i == 0:
            ax1.set_ylabel(f'{method.upper()} dim 2', fontsize=13)
        ax1.set_xlim(-1.2, 1.2)
        ax1.set_ylim(-1.2, 1.2)
        ax1.tick_params(labelsize=11)
        ax1.text(0.97, 0.97, f'1 point = 1 item\n {method_name} projection',
                 transform=ax1.transAxes, ha='right', va='top', fontsize=8.5, color='#444444',
                 bbox=dict(boxstyle='round,pad=0.20', facecolor='white', edgecolor='none', alpha=0.75))

        # -------- Lower density --------
        grid, density = angle_density(emb2d)
        ax2 = fig.add_subplot(gs[1, i])
        ax2.plot(grid, density, lw=2.0, color=color)
        ax2.fill_between(grid, density, color=color, alpha=0.28)
        ax2.set_title('Angular density', fontsize=12, pad=4)
        ax2.set_xlim(-np.pi, np.pi)
        ax2.set_xlabel('Angle', fontsize=13)
        if i == 0:
            ax2.set_ylabel('Density', fontsize=13)
        ax2.tick_params(labelsize=11)
        ax2.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        ax2.set_xticklabels([r'$-\pi$', r'$-\pi/2$', '0', r'$\pi/2$', r'$\pi$'])

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')                     # PDF 矢量图
        png_path = os.path.splitext(save_path)[0] + '.png'
        plt.savefig(png_path, bbox_inches='tight', dpi=200)             # 额外存一张 PNG 方便预览
        print(f'[VIS] saved to {save_path} and {png_path}')
    plt.close(fig)


class ModalGate(nn.Module):
    """逐物品的模态门控：输入 K 个模态拼接，输出 K 个权重（softmax）"""
    def __init__(self, dim, n_modal, temperature=1.0):
        super().__init__()
        self.temperature = temperature
        self.mlp = nn.Sequential(
            nn.Linear(n_modal * dim, dim),
            nn.GELU(),
            nn.Linear(dim, n_modal)
        )

    def forward(self, x):
        return F.softmax(self.mlp(x) / self.temperature, dim=-1)


class MLLMRec(GeneralRecommender):
    def __init__(self, config, dataset):
        super(MLLMRec, self).__init__(config, dataset)

        def _cfg(key, default):
            v = config[key]
            return default if v is None else v

        self.n_nodes = self.n_users + self.n_items
        self.dim_feat = config['feat_embed_dim']
        self.n_layers = config['n_ii_layers']
        self.n_layers_ui = config['n_ui_layers']
        self.knn_k = config['knn_k']
        self.knn_jac = config['knn_jac']
        self.pure = config['pure']
        self.drop_g = _cfg('drop_g', 0.1)

        self.sem_weight = _cfg('sem_weight', 0.0001)
        self.info_weight = _cfg('info_weight', 0.01)

        # ---------------- 多模态融合超参 ----------------
        self.use_mm = bool(_cfg('use_mm', True))              # False 则退化为只用 MLLM 语义特征
        self.mm_alpha_init = float(_cfg('mm_alpha', 0.1))     # 视觉/文本融合分支的残差系数初值（可学习）
        self.gate_temp = float(_cfg('gate_temp', 1.0))        # 门控温度，原版 0.1 偏尖锐

        # ---------------- OT loss 超参 ----------------
        self.ot_mode = str(_cfg('ot_mode', 'soft'))           # 'soft' = 松弛版，'strict' = 初始严格版
        self.ot_weight = float(_cfg('ot_weight', 0.2))        # 设 0 即关闭
        self.ot_tau = float(_cfg('ot_tau', 0.2))
        self.ot_rho = float(_cfg('ot_rho', 0.1))
        self.ot_smooth = float(_cfg('ot_smooth', 0.2))
        self.ot_prior_tau = float(_cfg('ot_prior_tau', 0.1))
        self.ot_iters = int(_cfg('ot_iters', 3))
        # 严格版的两个可选增强（默认关闭 = 与初始严格版完全一致）
        self.ot_strict_mask = bool(_cfg('ot_strict_mask', True))       # 屏蔽伪负样本
        self.ot_strict_smooth = float(_cfg('ot_strict_smooth', 0.2))    # 语义软目标权重

        # ---------------- 特征可视化 ----------------
        self.plot_feat = bool(_cfg('plot_feat', False))                 # True 时画特征分布图
        self.plot_mode = str(_cfg('plot_mode', 'raw'))                  # 'raw' / 'model'，见 plot_feature_distribution
        self.plot_method = str(_cfg('plot_method', 'tsne'))             # 'tsne' / 'pca'
        self.plot_path = str(_cfg('plot_path', 'item_rep_distribution.pdf'))
        self.plot_max_items = _cfg('plot_max_items', 0)                 # >0 时随机抽样这么多物品，加快 t-SNE
        self._plotted = False

        # load dataset info
        self.interaction_matrix = dataset.inter_matrix(form='coo').astype(np.float32)

        dataset_path = os.path.abspath(config['data_path'] + config['dataset'])
        mat_dir = os.path.join(dataset_path, 'mat')
        os.makedirs(mat_dir, exist_ok=True)

        self.item_feat_embedding = nn.Embedding.from_pretrained(self.item_feat, freeze=True)
        self.user_preference_feat_embedding = nn.Embedding.from_pretrained(self.user_preference_feat, freeze=True)

        self._jac_adj = None  # Jaccard kNN 只算一次，三个图共用

        # MLLM 物品图：沿用原文件名，兼容已有缓存
        self.ii_mat = self._load_or_build(
            os.path.join(mat_dir, 'ii_mat_{}_{}.pt'.format(self.knn_jac, self.pure)),
            self.item_feat_embedding.weight.detach())

        # 视觉 / 文本物品图（文件名带上 knn_k，避免和旧缓存混用）
        self.modal_names = []
        if self.use_mm:
            v_feat = getattr(self, 'v_feat', None)
            t_feat = getattr(self, 't_feat', None)
            if v_feat is not None:
                self.ii_mat_v = self._load_or_build(
                    os.path.join(mat_dir, 'ii_mat_v_{}_{}_{}.pt'.format(self.knn_k, self.knn_jac, self.pure)), v_feat)
                self.v_MLP = nn.Linear(v_feat.shape[1], 4 * self.dim_feat)
                self.v_MLP_1 = nn.Linear(4 * self.dim_feat, self.dim_feat)
                self.modal_names.append('v')
            if t_feat is not None:
                self.ii_mat_t = self._load_or_build(
                    os.path.join(mat_dir, 'ii_mat_t_{}_{}_{}.pt'.format(self.knn_k, self.knn_jac, self.pure)), t_feat)
                self.t_MLP = nn.Linear(t_feat.shape[1], 4 * self.dim_feat)
                self.t_MLP_1 = nn.Linear(4 * self.dim_feat, self.dim_feat)
                self.modal_names.append('t')
            if self.modal_names:
                # 门控对象：[MLLM, (视觉), (文本)]
                self.fusion_gate = ModalGate(self.dim_feat, 1 + len(self.modal_names), self.gate_temp)
                self.mm_alpha = nn.Parameter(torch.tensor(self.mm_alpha_init))
        self._jac_adj = None  # 释放

        self.norm_adj = self.get_norm_adj_mat().to(self.device)

        self.masked_adj = self.norm_adj
        self.edge_indices, self.edge_values = self.get_edge_info()
        self.edge_indices = self.edge_indices.to(self.device)
        self.edge_values = self.edge_values.to(self.device)

        self.user_embedding = nn.Embedding(self.n_users, self.dim_feat)
        self.item_embedding = nn.Embedding(self.n_items, self.dim_feat)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

        self.MLP = nn.Linear(self.item_feat.size(1), 4 * self.dim_feat)
        self.MLP_1 = nn.Linear(4 * self.dim_feat, self.dim_feat)

        self.MLP_u = nn.Linear(self.user_preference_feat.size(1), 4 * self.dim_feat)
        self.MLP_u_1 = nn.Linear(4 * self.dim_feat, self.dim_feat)

        # 训练集 (user, item) 的哈希 key，松弛版 OT 用来屏蔽伪负样本
        coo = self.interaction_matrix
        ui_keys = torch.from_numpy(coo.row.astype(np.int64) * self.n_items + coo.col.astype(np.int64))
        self.ui_keys = torch.sort(ui_keys).values.to(self.device)

        # raw 模式只用原始特征，不需要训练：建好模型后直接画图并退出
        if self.plot_feat and self.plot_mode == 'raw':
            self.plot_feature_distribution()
            raise SystemExit('[VIS] plot_mode=raw finished, exit without training.')

    # ======================================================================
    # 可视化
    # ======================================================================
    @torch.no_grad()
    def plot_feature_distribution(self, mode=None, save_path=None, method=None):
        """
        mode='raw'  : 三个原始特征 —— MLLM item_feat / v_feat / t_feat（不需要训练）
        mode='model': 与旧版代码一致 —— 原始 MLLM 特征 + 视觉/文本经 MLP + II_GCN 后的表示
                      （需要 use_mm=True，且应在训练后的权重上调用）
        """
        mode = mode or self.plot_mode
        save_path = save_path or self.plot_path
        method = method or self.plot_method

        feats, titles = [self.item_feat_embedding.weight], ['MLLM features']
        v_feat, t_feat = getattr(self, 'v_feat', None), getattr(self, 't_feat', None)

        if mode == 'raw':
            if v_feat is not None:
                feats.append(v_feat); titles.append('Visual features')
            if t_feat is not None:
                feats.append(t_feat); titles.append('Textual features')
        elif mode == 'model':
            if 'v' in self.modal_names:
                e_v = self.v_MLP_1(F.leaky_relu(self.v_MLP(self.v_feat)))
                feats.append(self.II_GCN(self.ii_mat_v, e_v)); titles.append('Visual features')
            if 't' in self.modal_names:
                e_t = self.t_MLP_1(F.leaky_relu(self.t_MLP(self.t_feat)))
                feats.append(self.II_GCN(self.ii_mat_t, e_t)); titles.append('Textual features')
            if len(feats) == 1:
                print('[VIS] WARNING: plot_mode=model needs use_mm=True; only MLLM features are plotted.')
        else:
            raise ValueError(f'Unknown plot_mode: {mode}')

        feats = [f.detach().float().cpu().numpy() for f in feats]

        max_items = int(self.plot_max_items or 0)
        if 0 < max_items < feats[0].shape[0]:
            idx = np.random.RandomState(42).choice(feats[0].shape[0], max_items, replace=False)
            feats = [f[idx] for f in feats]            # 各模态抽同一批物品

        plot_representation_distribution(feats, titles, save_path=save_path, method=method)

    # ======================================================================
    # 图构建
    # ======================================================================
    def _load_or_build(self, path, feat):
        if os.path.exists(path):
            return torch.load(path, map_location=self.device)
        mat = self.get_knn_adj_mat_adv(feat)
        torch.save(mat, path)
        return mat

    def _get_jaccard_adj(self):
        if self._jac_adj is None:
            dense_numpy = self.interaction_matrix.toarray()            # float32
            A = torch.tensor(dense_numpy, dtype=torch.float32).T
            intersection = torch.mm(A, A.T)
            sum_a = A.sum(dim=1, keepdim=True)
            sum_b = sum_a.T
            union = sum_a + sum_b - intersection
            jaccard = (intersection / (union + 1e-7)).to(self.device)
            # 与原实现保持一致（依赖 float32 舍入，见对话说明）；
            # 更稳的写法：jaccard.fill_diagonal_(0); jaccard[(intersection == union).to(self.device)] = 0
            jaccard[jaccard == 1.] = 0
            self._jac_adj = build_knn_neighbourhood(jaccard, self.knn_jac)
            del A, intersection, union, jaccard
        return self._jac_adj

    def get_knn_adj_mat_adv(self, mm_embeddings):
        mm_embeddings = mm_embeddings.to(self.device).float()
        context_norm = mm_embeddings.div(torch.norm(mm_embeddings, p=2, dim=-1, keepdim=True))
        sim = torch.mm(context_norm, context_norm.transpose(1, 0))
        adj = build_knn_neighbourhood(sim, self.knn_k)
        del sim
        adj[adj < self.pure] = 0
        adj[adj >= self.pure] = 1.

        mat = adj + self._get_jaccard_adj()
        ii_mat = get_dense_laplacian(mat, normalization='sym')
        return ii_mat.to_sparse()

    def get_norm_adj_mat(self):
        A = sp.dok_matrix((self.n_users + self.n_items,
                           self.n_users + self.n_items), dtype=np.float32)
        inter_M = self.interaction_matrix
        inter_M_t = self.interaction_matrix.transpose()
        data_dict = dict(zip(zip(inter_M.row, inter_M.col + self.n_users),
                             [1] * inter_M.nnz))
        data_dict.update(dict(zip(zip(inter_M_t.row + self.n_users, inter_M_t.col),
                                  [1] * inter_M_t.nnz)))
        A._update(data_dict)
        sumArr = (A > 0).sum(axis=1)
        diag = np.array(sumArr.flatten())[0] + 1e-7
        diag = np.power(diag, -0.5)
        D = sp.diags(diag)
        L = D * A * D
        L = sp.coo_matrix(L)
        i = torch.LongTensor(np.array([L.row, L.col]))
        data = torch.FloatTensor(L.data)
        return torch.sparse.FloatTensor(i, data, torch.Size((self.n_nodes, self.n_nodes)))

    def get_edge_info(self):
        rows = torch.from_numpy(self.interaction_matrix.row)
        cols = torch.from_numpy(self.interaction_matrix.col)
        edges = torch.stack([rows, cols]).type(torch.LongTensor)
        values = self.normalize_adj_g(edges, torch.Size((self.n_users, self.n_items)))
        return edges, values

    def normalize_adj_g(self, indices, adj_size):
        adj = torch.sparse.FloatTensor(indices, torch.ones_like(indices[0]), adj_size)
        row_sum = 1e-7 + torch.sparse.sum(adj, -1).to_dense()
        col_sum = 1e-7 + torch.sparse.sum(adj.t(), -1).to_dense()
        r_inv_sqrt = torch.pow(row_sum, -0.5)
        rows_inv_sqrt = r_inv_sqrt[indices[0]]
        c_inv_sqrt = torch.pow(col_sum, -0.5)
        cols_inv_sqrt = c_inv_sqrt[indices[1]]
        return rows_inv_sqrt * cols_inv_sqrt

    def pre_epoch_processing(self):
        if self.drop_g <= .0:
            self.masked_adj = self.norm_adj
            return
        degree_len = int(self.edge_values.size(0) * (1. - self.drop_g))
        degree_idx = torch.multinomial(self.edge_values, degree_len)
        keep_indices = self.edge_indices[:, degree_idx]
        keep_values = self.normalize_adj_g(keep_indices, torch.Size((self.n_users, self.n_items)))
        all_values = torch.cat((keep_values, keep_values))
        keep_indices[1] += self.n_users
        all_indices = torch.cat((keep_indices, torch.flip(keep_indices, [0])), 1)
        self.masked_adj = torch.sparse.FloatTensor(all_indices, all_values, self.norm_adj.shape).to(self.device)

    # ======================================================================
    # 前向
    # ======================================================================
    def UI_GCN(self, mat, user, item):
        embeddings = torch.cat((user, item), dim=0)
        all_embeddings = [embeddings]
        for i in range(self.n_layers_ui):
            embeddings = torch.sparse.mm(mat, embeddings)
            all_embeddings += [embeddings]
        all_embeddings = torch.stack(all_embeddings, dim=1).sum(dim=1)
        return torch.split(all_embeddings, [self.n_users, self.n_items], dim=0)

    def II_GCN(self, mat, embeddings):
        all_embeddings = [embeddings]
        for i in range(self.n_layers):
            embeddings = torch.sparse.mm(mat, embeddings)
            all_embeddings += [embeddings]
        return torch.stack(all_embeddings, dim=1).sum(dim=1)

    def item_semantic(self):
        """
        物品语义初始表示：MLLM 特征为主干，视觉/文本各自在自己的物品图上传播后，
        与 MLLM 一起经逐物品门控融合，再以可学习系数 mm_alpha 残差加回主干。
        """
        e_mllm = self.MLP_1(F.leaky_relu(self.MLP(self.item_feat_embedding.weight)))
        if not self.modal_names:
            return e_mllm

        branches = [F.normalize(e_mllm, dim=-1)]
        if 'v' in self.modal_names:
            e_v = self.v_MLP_1(F.leaky_relu(self.v_MLP(self.v_feat)))
            branches.append(F.normalize(self.II_GCN(self.ii_mat_v, e_v), dim=-1))
        if 't' in self.modal_names:
            e_t = self.t_MLP_1(F.leaky_relu(self.t_MLP(self.t_feat)))
            branches.append(F.normalize(self.II_GCN(self.ii_mat_t, e_t), dim=-1))

        stacked = torch.stack(branches, dim=1)                       # [N, K, d]
        w = self.fusion_gate(torch.cat(branches, dim=-1))            # [N, K]
        fused = (w.unsqueeze(-1) * stacked).sum(dim=1)               # [N, d]
        return branches[0] + self.mm_alpha * fused

    def forward(self, adj):
        e_u, e_i = self.UI_GCN(adj, self.user_embedding.weight, self.item_embedding.weight)
        e_i = e_i + self.II_GCN(self.ii_mat, e_i)

        h_u_sem = self.MLP_u_1(F.leaky_relu(self.MLP_u(self.user_preference_feat_embedding.weight)))
        e_i_sem = self.item_semantic()
        # 融合后的物品语义经 U-I 图传播，用户侧也能吸收到视觉/文本信息
        h_u_sem, e_i_sem = self.UI_GCN(adj, h_u_sem, e_i_sem)
        h_i_sem = e_i_sem + self.II_GCN(self.ii_mat, e_i_sem)

        h_u_sem = self.sem_weight * F.normalize(h_u_sem)
        h_i_sem = self.sem_weight * F.normalize(h_i_sem)

        return e_u, h_u_sem, e_i, h_i_sem

    # ======================================================================
    # 损失
    # ======================================================================
    def bpr_loss(self, users, pos_items, neg_items):
        pos_scores = torch.sum(torch.mul(users, pos_items), dim=1)
        neg_scores = torch.sum(torch.mul(users, neg_items), dim=1)
        return -torch.mean(F.logsigmoid(pos_scores - neg_scores))

    def InfoNCE(self, view1, view2, temperature):
        view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)
        pos_score = torch.exp((view1 * view2).sum(dim=-1) / temperature)
        ttl_score = torch.exp(torch.matmul(view1, view2.transpose(0, 1)) / temperature).sum(dim=1)
        return torch.mean(-torch.log(pos_score / ttl_score))

    def calculate_loss(self, interaction):
        users = interaction[0]
        pos_items = interaction[1]
        neg_items = interaction[2]

        u_collab, u_sem, i_collab, i_sem = self.forward(self.masked_adj)

        ua = torch.cat((u_collab, u_sem), dim=1)
        ia = torch.cat((i_collab, i_sem), dim=1)

        u_g = ua[users]
        pos_i_g = ia[pos_items]
        neg_i_g = ia[neg_items]

        batch_mf_loss = self.bpr_loss(u_g, pos_i_g, neg_i_g)

        info_loss = self.info_weight * (self.InfoNCE(u_collab[users], u_sem[users], 0.2)
                                        + self.InfoNCE(i_collab[pos_items], i_sem[pos_items], 0.2))

        loss = batch_mf_loss + info_loss
        if self.ot_weight > 0:
            if self.ot_mode == 'strict':
                ot_loss = self.strict_ot_loss(u_g, pos_i_g, neg_i_g, users, pos_items, neg_items)
            else:
                ot_loss = self.soft_ot_loss(u_g, pos_i_g, neg_i_g, users, pos_items, neg_items)
            loss = loss + self.ot_weight * ot_loss
        return loss

    # ---------------- 初始严格版 OT ----------------
    def strict_ot_loss(self, u_feat, pos_feat, neg_feat, users=None, pos_items=None, neg_items=None):
        """
        温度 0.1；列容量 正:负 = 1:0.1；平衡 Sinkhorn，最后更新列（硬约束不变）。
        可选：
          ot_strict_mask   —— 屏蔽该用户训练集中其实交互过的列（对角分配始终可行，不会无解）
          ot_strict_smooth —— 目标 = (1-λ)·对角 + λ·语义先验；λ=0 时与原来的 -log P_ii 完全相同
        """
        B = u_feat.size(0)
        device = u_feat.device
        u = F.normalize(u_feat, dim=1)
        i = F.normalize(torch.cat([pos_feat, neg_feat], dim=0), dim=1)
        log_K = (u @ i.t()) / 0.1

        use_mask = self.ot_strict_mask and users is not None
        use_smooth = self.ot_strict_smooth > 0 and pos_items is not None
        if use_mask or use_smooth:
            items = torch.cat([pos_items, neg_items])
            eye = torch.zeros(B, 2 * B, dtype=torch.bool, device=device)
            eye[:, :B] = torch.eye(B, dtype=torch.bool, device=device)
            ignore = (self._is_observed(users, items) & ~eye) if use_mask \
                else torch.zeros_like(eye)
            if use_mask:
                log_K = log_K.masked_fill(ignore, -1e4)

        P = self.strict_sinkhorn(log_K, n_iters=3)

        if not use_smooth:
            return -torch.log(torch.diag(P[:, :B]) + 1e-8).mean()

        target = self._semantic_target(items, eye, ignore, self.ot_strict_smooth)
        return -(target * torch.log(P + 1e-8)).sum(dim=1).mean()

    def _semantic_target(self, items, eye, ignore, smooth):
        """(1-smooth)·one-hot 对角 + smooth·以正样本为锚点的 MLLM 语义先验（不回传梯度）"""
        B = eye.size(0)
        with torch.no_grad():
            f = F.normalize(self.item_feat_embedding.weight[items], dim=1)
            prior = (f[:B] @ f.t()) / self.ot_prior_tau
            prior = prior.masked_fill(ignore, -1e4).softmax(dim=1)
            return (1 - smooth) * eye.float() + smooth * prior

    def strict_sinkhorn(self, log_K, n_iters=3):
        B = log_K.shape[0]
        device = log_K.device
        a = torch.ones(B, device=device)
        b = torch.cat([torch.ones(B, device=device), 0.10 * torch.ones(B, device=device)])
        b = B * b / b.sum()
        log_a, log_b = torch.log(a), torch.log(b)
        u = torch.zeros(B, device=device)
        v = torch.zeros(2 * B, device=device)
        for _ in range(n_iters):
            u = log_a - torch.logsumexp(log_K + v.unsqueeze(0), dim=1)
            v = log_b - torch.logsumexp(log_K + u.unsqueeze(1), dim=0)
        return torch.exp(log_K + u.unsqueeze(1) + v.unsqueeze(0))

    # ---------------- 松弛版 OT ----------------
    def _is_observed(self, users, items):
        q = users.unsqueeze(1) * self.n_items + items.unsqueeze(0)
        return torch.isin(q, self.ui_keys)

    def soft_ot_loss(self, u_feat, pos_feat, neg_feat, users, pos_items, neg_items):
        """
        1) 列约束 KL 松弛（unbalanced OT），最后更新行；
        2) 屏蔽该用户训练集中其实交互过的列；
        3) 目标 = (1-smooth)*对角 + smooth*语义先验（冻结 MLLM 物品特征）。
        """
        B = u_feat.size(0)
        device = u_feat.device
        items = torch.cat([pos_items, neg_items])
        u = F.normalize(u_feat, dim=1)
        i = F.normalize(torch.cat([pos_feat, neg_feat], dim=0), dim=1)
        log_K = (u @ i.t()) / self.ot_tau

        eye = torch.zeros(B, 2 * B, dtype=torch.bool, device=device)
        eye[:, :B] = torch.eye(B, dtype=torch.bool, device=device)
        ignore = self._is_observed(users, items) & ~eye
        log_K = log_K.masked_fill(ignore, -1e4)

        log_P = self.unbalanced_sinkhorn(log_K, n_iters=self.ot_iters)
        log_P = log_P - torch.logsumexp(log_P, dim=1, keepdim=True)

        target = self._semantic_target(items, eye, ignore, self.ot_smooth)
        return -(target * log_P).sum(dim=1).mean()

    def unbalanced_sinkhorn(self, log_K, n_iters=5):
        B, M = log_K.shape
        device, dtype = log_K.device, log_K.dtype
        log_a = torch.zeros(B, device=device, dtype=dtype)
        log_b = torch.full((M,), math.log(B / M), device=device, dtype=dtype)
        fi = self.ot_rho / (self.ot_rho + self.ot_tau)
        u = torch.zeros(B, device=device, dtype=dtype)
        v = torch.zeros(M, device=device, dtype=dtype)
        for _ in range(n_iters):
            v = fi * (log_b - torch.logsumexp(log_K + u.unsqueeze(1), dim=0))
            u = log_a - torch.logsumexp(log_K + v.unsqueeze(0), dim=1)
        return log_K + u.unsqueeze(1) + v.unsqueeze(0)

    # ======================================================================
    def full_sort_predict(self, interaction):
        # model 模式：在第一次评测时（已训练 eval_step 个 epoch）画一次，之后继续正常训练
        if self.plot_feat and self.plot_mode == 'model' and not self._plotted:
            self._plotted = True
            self.plot_feature_distribution()
        user = interaction[0]
        u_collab, u_sem, i_collab, i_sem = self.forward(self.norm_adj)
        restore_user_e = torch.cat((u_collab, u_sem), dim=1)
        restore_item_e = torch.cat((i_collab, i_sem), dim=1)
        return torch.matmul(restore_user_e[user], restore_item_e.transpose(0, 1))
