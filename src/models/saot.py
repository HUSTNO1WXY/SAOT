import torch
import torch.nn as nn
import torch.nn.functional as F

from models.mllmrec import MLLMRec


class MLLMRecPro(MLLMRec):
    """
    在 MLLMRec 基础上，把多模态从“辅助对齐分支”改为“直接参与打分的 side 表示”，
    骨架借鉴目前 Amazon(Baby/Sports/Clothing) 上表现最好的几类方法的共同 trick：

      [T1] 冻结的逐模态 item-item kNN 图 (FREEDOM / MENTOR)：
           MLLM 用 ii_mat（MLLM kNN + Jaccard），视觉/文本用 ii_mat_v / ii_mat_t（父类已构建并缓存）
      [T2] 行为引导的模态净化 (MGCN)：f_m = MLP_m(x_m) ⊙ σ(W_m · e_item_id)
      [T3] 用户模态表示 = 归一化 R · 物品模态表示 (MGCN)；
           MLLM 模态额外加上 MLLM 用户偏好特征（同样经用户 ID 净化）—— 我们独有的信息
      [T4] 行为感知融合 (MGCN)：注意力求 common，各模态 specific = h_m - common，
           specific 再由 ID 表示门控；side = (common + Σ specific) / (K+1)
      [T5] 最终表示 = content(ID 协同) + side_weight · side，BPR 与推理都用它
      [T6] side ↔ content 的 InfoNCE (MGCN)，权重 info_weight
      [T7] 可选：逐模态 BPR (MENTOR 式)，modal_bpr_weight
      [Ours] OT loss（soft / strict + MLLM 语义先验软目标）作用在最终融合表示上
    协同分支（UI LightGCN + 度敏感边丢弃 + ii_mat 传播 + 可选 XSimGCL / uu 图）沿用父类。
    """

    def __init__(self, config, dataset):
        super(MLLMRecPro, self).__init__(config, dataset)
        assert self.use_sem, 'MLLMRecPro 需要 use_sem=True'

        def _cfg(key, default):
            v = config[key]
            return default if v is None else v

        d = self.dim_feat
        self.side_weight = float(_cfg('side_weight', 1.0))
        self.n_mm_layers = int(_cfg('n_mm_layers', 1))
        self.user_pref_weight = float(_cfg('user_pref_weight', 1.0))
        self.side_cl_tau = float(_cfg('side_cl_tau', 0.2))
        self.modal_bpr_weight = float(_cfg('modal_bpr_weight', 0.0))
        self.use_purify = bool(_cfg('use_purify', True))

        self.mods = ['mllm'] + list(self.modal_names)
        self.mod_graph = {'mllm': 'ii_mat', 'v': 'ii_mat_v', 't': 'ii_mat_t'}

        self.purify_gate = nn.ModuleDict({m: nn.Sequential(nn.Linear(d, d), nn.Sigmoid()) for m in self.mods})
        self.user_purify = nn.Sequential(nn.Linear(d, d), nn.Sigmoid())
        self.query_common = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1, bias=False))
        self.prefer_gate = nn.ModuleDict({m: nn.Sequential(nn.Linear(d, d), nn.Sigmoid()) for m in self.mods})

        # 对称归一化的 user-item 矩阵 R（全量，不做丢边）
        self.R = torch.sparse_coo_tensor(self.edge_indices, self.edge_values,
                                         (self.n_users, self.n_items)).coalesce()

        # 父类中仅供旧融合使用、这里不用的参数：删掉以免混淆
        for name in ('fusion_gate',):
            if hasattr(self, name):
                delattr(self, name)

    # ------------------------------------------------------------------
    def _raw_modal(self, m):
        if m == 'mllm':
            return self.MLP_1(F.leaky_relu(self.MLP(self.item_feat_embedding.weight)))
        if m == 'v':
            return self.v_MLP_1(F.leaky_relu(self.v_MLP(self.v_feat)))
        return self.t_MLP_1(F.leaky_relu(self.t_MLP(self.t_feat)))

    def modal_embeddings(self):
        """返回 {m: [n_users + n_items, d]} 的逐模态表示"""
        item_id = self.item_embedding.weight
        out = {}
        for m in self.mods:
            f = self._raw_modal(m)
            if self.use_purify:
                f = f * self.purify_gate[m](item_id)                         # [T2]
            mat = getattr(self, self.mod_graph[m])
            for _ in range(self.n_mm_layers):                                # [T1]
                f = torch.sparse.mm(mat, f)
            h_u = torch.sparse.mm(self.R, f)                                 # [T3]
            if m == 'mllm' and self.user_pref_weight > 0:
                p = self.MLP_u_1(F.leaky_relu(self.MLP_u(self.user_preference_feat_embedding.weight)))
                if self.use_purify:
                    p = p * self.user_purify(self.user_embedding.weight)
                h_u = h_u + self.user_pref_weight * p
            out[m] = torch.cat([h_u, f], dim=0)
        return out

    def fuse(self, modal, content):
        """[T4] 行为感知融合"""
        hs = [modal[m] for m in self.mods]
        if len(hs) == 1:
            return hs[0]
        att = torch.cat([self.query_common(h) for h in hs], dim=-1).softmax(dim=-1)   # [N, K]
        common = (att.unsqueeze(-1) * torch.stack(hs, dim=1)).sum(dim=1)
        side = common
        for m, h in zip(self.mods, hs):
            side = side + self.prefer_gate[m](content) * (h - common)
        return side / (len(hs) + 1)

    def forward(self, adj, perturb=False):
        cl_views = None
        if perturb:
            e_u, e_i, cl_views = self.UI_GCN(adj, self.user_embedding.weight, self.item_embedding.weight, perturb=True)
        else:
            e_u, e_i = self.UI_GCN(adj, self.user_embedding.weight, self.item_embedding.weight)
        e_i = e_i + self.II_GCN(self.ii_mat, e_i)
        if self.uu_mat is not None:
            e_u = e_u + self.II_GCN(self.uu_mat, e_u, n_layers=self.n_uu_layers)
        content = torch.cat([e_u, e_i], dim=0)

        modal = self.modal_embeddings()
        side = self.fuse(modal, content)
        final = content + self.side_weight * side                            # [T5]
        return final, content, side, modal, cl_views

    def _split(self, x):
        return torch.split(x, [self.n_users, self.n_items], dim=0)

    # ------------------------------------------------------------------
    def calculate_loss(self, interaction):
        users, pos_items, neg_items = interaction[0], interaction[1], interaction[2]

        perturb = self.cl_weight > 0
        final, content, side, modal, cl_views = self.forward(self.masked_adj, perturb=perturb)
        f_u, f_i = self._split(final)
        u_g, pos_g, neg_g = f_u[users], f_i[pos_items], f_i[neg_items]

        loss = self.bpr_loss(u_g, pos_g, neg_g)

        if self.info_weight > 0:                                             # [T6]
            c_u, c_i = self._split(content)
            s_u, s_i = self._split(side)
            uu, ii = torch.unique(users), torch.unique(pos_items)
            loss = loss + self.info_weight * (self.InfoNCE(s_u[uu], c_u[uu], self.side_cl_tau)
                                              + self.InfoNCE(s_i[ii], c_i[ii], self.side_cl_tau))

        if self.modal_bpr_weight > 0:                                        # [T7]
            mb = 0.
            for m in self.mods:
                m_u, m_i = self._split(modal[m])
                mb = mb + self.bpr_loss(m_u[users], m_i[pos_items], m_i[neg_items])
            loss = loss + self.modal_bpr_weight * mb / len(self.mods)

        if self.ot_weight > 0:                                               # [Ours]
            if self.ot_mode == 'strict':
                ot = self.strict_ot_loss(u_g, pos_g, neg_g, users, pos_items, neg_items)
            else:
                ot = self.soft_ot_loss(u_g, pos_g, neg_g, users, pos_items, neg_items)
            loss = loss + self.ot_weight * ot

        if perturb:
            loss = loss + self.cl_weight * self.cl_loss(cl_views, users, pos_items)

        if self.reg_weight > 0:
            loss = loss + self.reg_weight * self.reg_loss(users, pos_items, neg_items)
        return loss

    def full_sort_predict(self, interaction):
        user = interaction[0]
        final, _, _, _, _ = self.forward(self.norm_adj)
        f_u, f_i = self._split(final)
        if self.score_norm:
            f_u, f_i = F.normalize(f_u, dim=1), F.normalize(f_i, dim=1)
        return torch.matmul(f_u[user], f_i.transpose(0, 1))
