from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch

torch.autograd.set_detect_anomaly(True)
import torch.nn as nn
import torch.nn.functional as F
import os


try:
    from torch_geometric.nn import GlobalAttention
except ImportError:
    raise ImportError("Please install torch_geometric: pip install torch_geometric")

try:
    from transformers import CLIPProcessor, CLIPModel
except ImportError:
    raise ImportError("Please install transformers: pip install transformers")


class LocalPLIPEncoder(nn.Module):
    def __init__(self, local_path):
        super().__init__()
        if not os.path.exists(local_path):
            raise FileNotFoundError(f"[Error] Path not found: {local_path}")
        try:
            self.model = CLIPModel.from_pretrained(local_path, local_files_only=True)
            self.processor = CLIPProcessor.from_pretrained(local_path, local_files_only=True)
        except Exception as e:
            raise e
        for param in self.model.parameters():
            param.requires_grad = False
        self.out_dim = self.model.config.projection_dim

    def forward(self, text_list, device):
        inputs = self.processor(
            text=text_list, return_tensors="pt", padding=True, truncation=True, max_length=77
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        text_features = self.model.get_text_features(**inputs)
        return text_features


class SemanticFeatureSelection(nn.Module):
    """Compute text relevance and channel-scaled routing features."""

    def __init__(self, dim):
        super().__init__()
        self.channel_rescaling = nn.Parameter(torch.ones(dim))

    def forward(self, h_nodes, text_embedding):

        h_norm = F.normalize(h_nodes, p=2, dim=-1)
        t_norm = F.normalize(text_embedding, p=2, dim=-1).unsqueeze(1)

        similarity = torch.sum(h_norm * t_norm, dim=-1)

        selection_scores = torch.clamp(similarity, min=0).unsqueeze(-1)

        h_rescaled = h_nodes * self.channel_rescaling.view(1, 1, -1)
        h_td = h_rescaled * selection_scores

        return h_td, selection_scores


class HypergraphConv(nn.Module):
    """Aggregate visual features from nodes to hyperedges and back to nodes."""

    def __init__(self, in_dim, out_dim, dropout=0.25):
        super().__init__()
        self.theta = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.LeakyReLU()

    def forward(self, x, H):

        hyperedge_feat = torch.matmul(H.transpose(1, 2), x)

        x_new = torch.matmul(H, hyperedge_feat)

        x_new = self.theta(x_new)
        x_new = self.act(x_new)

        return self.dropout(x_new)


class T_HERO_MIL(nn.Module):
    def __init__(
        self,
        in_dim=1024,
        dim_hidden=512,
        topk=6,
        num_classes=2,
        dropout=0.25,
        clip_model_name="plip",
        text_prompts=None,
        gamma=1.0,
        delta=0.1,
        aux_loss_weight=0.4,
        **kwargs,
    ):
        super().__init__()

        self.topk = topk
        self.dim_hidden = dim_hidden
        self.num_classes = num_classes
        self.aux_loss_weight = aux_loss_weight
        self.gamma = gamma
        self.delta = delta

        if text_prompts is None:
            self.text_prompts = [f"Class {i}" for i in range(num_classes)]
        else:
            self.text_prompts = text_prompts

        self._fc1 = nn.Sequential(nn.Linear(in_dim, dim_hidden), nn.LeakyReLU())
        self.norm = nn.LayerNorm(dim_hidden)
        self.dropout = nn.Dropout(dropout)

        self.W_head = nn.Linear(dim_hidden, dim_hidden)
        self.W_tail = nn.Linear(dim_hidden, dim_hidden)
        self.linear1 = nn.Linear(dim_hidden, dim_hidden)
        self.linear2 = nn.Linear(dim_hidden, dim_hidden)
        self.scale = dim_hidden**-0.5

        self.hgnn_layer = HypergraphConv(dim_hidden, dim_hidden, dropout=dropout)

        self.sfs_projector = nn.Sequential(
            nn.Linear(dim_hidden, dim_hidden),
            nn.LeakyReLU(),
            nn.LayerNorm(dim_hidden),
            nn.Dropout(dropout),
        )
        self.feature_selection = SemanticFeatureSelection(dim_hidden)
        self.stage2_norm = nn.LayerNorm(dim_hidden)

        self.fusion_net = nn.Sequential(
            nn.Linear(dim_hidden * 2, dim_hidden // 2),
            nn.ReLU(),
            nn.Linear(dim_hidden // 2, 1),
            nn.Sigmoid(),
        )

        self.att_net = nn.Sequential(
            nn.Linear(dim_hidden, dim_hidden // 2), nn.LeakyReLU(), nn.Linear(dim_hidden // 2, 1)
        )
        self.readout = GlobalAttention(self.att_net)
        self.plip_encoder = LocalPLIPEncoder(local_path=clip_model_name)
        self.text_projector = nn.Sequential(
            nn.Linear(self.plip_encoder.out_dim, dim_hidden), nn.LayerNorm(dim_hidden), nn.ReLU()
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6592)
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim_hidden, num_heads=2, dropout=0.1)

        self.cls_criterion = nn.CrossEntropyLoss()
        self.ranking_criterion = nn.MarginRankingLoss(margin=0.2)

    def _get_text_embeddings(self, device):
        flat_prompts = []
        class_indices = []

        for i, phrases in enumerate(self.text_prompts):
            if isinstance(phrases, str):
                phrases = [phrases]
            flat_prompts.extend(phrases)
            class_indices.extend([i] * len(phrases))

        with torch.no_grad():
            raw_feats = self.plip_encoder(flat_prompts, device)
            raw_feats = F.normalize(raw_feats, dim=-1, eps=1e-6)

        feats = self.text_projector(raw_feats)
        class_feats_list = []
        class_indices_tensor = torch.tensor(class_indices, device=device)

        for i in range(self.num_classes):
            mask = class_indices_tensor == i
            if mask.sum() > 0:
                cls_feat = feats[mask].mean(dim=0)
            else:
                cls_feat = feats[0] * 0
            cls_feat = F.normalize(cls_feat, dim=-1)
            class_feats_list.append(cls_feat)

        final_class_feats = torch.stack(class_feats_list)
        return final_class_feats

    def _graph_reasoning_step(self, h, h_td=None):
        """Route with h_td and aggregate visual h. Both have shape (B, N, D)."""
        feat_for_structure = h_td if h_td is not None else h

        e_h = self.W_head(feat_for_structure)
        e_t = self.W_tail(feat_for_structure)

        attn_logit = (e_h * self.scale) @ e_t.transpose(-2, -1)
        topk_weight, topk_index = torch.topk(attn_logit, k=self.topk, dim=-1)

        topk_prob = F.softmax(topk_weight, dim=2)

        B, N, D = h.shape
        batch_indices = torch.arange(B).view(-1, 1, 1).to(h.device)

        Nb_h = h[batch_indices, topk_index, :]

        center_expand = h.unsqueeze(2)
        eh_r = torch.mul(topk_prob.unsqueeze(-1), Nb_h) + torch.matmul(
            (1 - topk_prob).unsqueeze(-1), center_expand
        )

        e_h_viz = self.W_head(h)
        e_h_expand = e_h_viz.unsqueeze(2).expand(-1, -1, self.topk, -1)

        gate = torch.tanh(e_h_expand + eh_r)

        attn_weight = torch.einsum("bijk,bijk->bij", Nb_h, gate)
        attn_prob = F.softmax(attn_weight, dim=2).unsqueeze(3)

        h_aggregated = torch.sum(attn_prob * Nb_h, dim=2)

        sum_emb = F.leaky_relu(self.linear1(e_h_viz + h_aggregated))
        bi_emb = F.leaky_relu(self.linear2(e_h_viz * h_aggregated))

        return self.dropout(sum_emb + bi_emb)

    def _otsu_threshold(self, scores):
        min_s, max_s = scores.min(), scores.max()
        if max_s - min_s < 1e-6:
            return (min_s + max_s) / 2

        scores_norm = (scores - min_s) / (max_s - min_s)
        scores_int = (scores_norm * 255).long()

        counts = torch.bincount(scores_int, minlength=256).float()
        p = counts / counts.sum()

        omega = torch.cumsum(p, dim=0)
        mu = torch.cumsum(p * torch.arange(256, device=scores.device), dim=0)
        mu_t = mu[-1]

        valid_mask = (omega > 0) & (omega < 1)
        sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1 - omega) + 1e-6)

        best_idx = torch.argmax(sigma_b * valid_mask)
        threshold_norm = best_idx.float() / 255.0

        final_thresh = threshold_norm * (max_s - min_s) + min_s
        return final_thresh

    def build_text_guided_hypergraph(self, selection_scores, num_nodes):
        """Return (B, N, 3) membership for high, ambiguous, and background relevance."""
        B, N, _ = selection_scores.shape
        device = selection_scores.device

        num_hyperedges = 3
        H = torch.zeros(B, N, num_hyperedges, device=device)
        scores = selection_scores.squeeze(-1)

        ABSOLUTE_FLOOR = 0.5

        for b in range(B):
            current_scores = scores[b]

            otsu_thresh = self._otsu_threshold(current_scores)

            real_thresh = max(otsu_thresh, ABSOLUTE_FLOOR)

            mask_high = current_scores > (real_thresh + 0.05)
            mask_low = current_scores < (otsu_thresh - 0.05)
            mask_mid = (~mask_high) & (~mask_low)

            if mask_high.sum() > 0:
                H[b, mask_high, 0] = 1.0
            if mask_mid.sum() > 0:
                H[b, mask_mid, 1] = 1.0
            if mask_low.sum() > 0:
                H[b, mask_low, 2] = 1.0

        return H

    def forward(self, x, label=None, return_WSI_attn=False):
        """Process one slide with x shaped (1, N, in_dim), where N >= topk."""

        x = self._fc1(x)
        x = (x + x.mean(dim=1, keepdim=True)) * 0.5

        h_nodes_1 = self._graph_reasoning_step(x, h_td=None)

        h_wsi_1 = self.readout(h_nodes_1.squeeze(0), batch=None)
        h_wsi_1 = self.norm(h_wsi_1)
        text_feats = self._get_text_embeddings(x.device)
        logits_1 = self.logit_scale.exp() * (
            F.normalize(h_wsi_1, dim=-1) @ F.normalize(text_feats, dim=-1).t()
        )

        target_idx = logits_1.detach().argmax(dim=-1)
        target_text_emb = text_feats[target_idx]

        h_nodes_for_sfs = self.sfs_projector(h_nodes_1)
        h_nodes_for_sfs_norm = F.normalize(h_nodes_for_sfs, p=2, dim=-1)

        h_td, selection_scores = self.feature_selection(h_nodes_for_sfs_norm, target_text_emb)

        h_nodes_1_norm = self.stage2_norm(h_nodes_1)

        h_gat = self._graph_reasoning_step(h_nodes_1_norm, h_td=h_td)

        H_text = self.build_text_guided_hypergraph(selection_scores, h_nodes_1.shape[1])
        h_hyper = self.hgnn_layer(h_nodes_1_norm, H_text)

        concat_feat = torch.cat([h_gat, h_hyper], dim=-1)
        alpha = self.fusion_net(concat_feat)

        h_fused = h_nodes_1 + alpha * h_gat + (1 - alpha) * h_hyper

        h_wsi_2 = self.readout(h_fused.squeeze(0), batch=None)
        h_wsi_2 = self.norm(h_wsi_2)

        text_q = text_feats.unsqueeze(1)
        img_kv = h_fused.permute(1, 0, 2)
        refined_text, _ = self.cross_attn(query=text_q, key=img_kv, value=img_kv)
        final_text_feats = text_feats + refined_text.squeeze(1)
        logits_2 = self.logit_scale.exp() * (
            F.normalize(h_wsi_2, dim=-1) @ F.normalize(final_text_feats, dim=-1).t()
        )

        top_feats, bot_feats = self.get_dynamic_graph_features(h_fused, h_wsi_2)
        ranking_loss = self.compute_ranking_loss(top_feats, bot_feats, target_text_emb)

        top_mean_norm = F.normalize(top_feats.mean(dim=1), p=2, dim=-1)
        h_wsi_2_norm = F.normalize(h_wsi_2, p=2, dim=-1)
        consistency_loss = F.mse_loss(top_mean_norm, h_wsi_2_norm)

        results = {
            "logits_initial": logits_1,
            "logits_final": logits_2,
            "losses": {"ranking_loss": ranking_loss, "consistency_loss": consistency_loss},
        }
        if return_WSI_attn:
            results["selection_scores"] = selection_scores
        return results

    def compute_total_loss(self, logits_initial, logits_final, labels, losses_dict):
        loss_cls_final = self.cls_criterion(logits_final, labels)
        loss_cls_init = self.cls_criterion(logits_initial, labels)
        ranking = losses_dict["ranking_loss"]
        consistency = losses_dict["consistency_loss"]
        total = (
            loss_cls_final
            + self.aux_loss_weight * loss_cls_init
            + self.delta * ranking
            + self.gamma * consistency
        )
        return {
            "total_loss": total,
            "final_cls_loss": loss_cls_final,
            "initial_cls_loss": loss_cls_init,
            "ranking_loss": ranking,
            "consistency_loss": consistency,
        }

    def get_dynamic_graph_features(self, nodes, global_feat):
        scores = torch.einsum("bnd,bd->bn", nodes, global_feat)
        _, topk_idx = torch.topk(scores, self.topk, dim=1)
        _, botk_idx = torch.topk(scores, self.topk, dim=1, largest=False)
        top_feats = nodes[0, topk_idx[0]].unsqueeze(0)
        bot_feats = nodes[0, botk_idx[0]].unsqueeze(0)
        return top_feats, bot_feats

    def compute_ranking_loss(self, top, bot, target_text_emb):
        target = torch.ones(top.size(0)).to(top.device)
        sim_top = F.cosine_similarity(top, target_text_emb.unsqueeze(1), dim=-1).mean(1)
        sim_bot = F.cosine_similarity(bot, target_text_emb.unsqueeze(1), dim=-1).mean(1)
        return self.ranking_criterion(sim_top, sim_bot, target)
