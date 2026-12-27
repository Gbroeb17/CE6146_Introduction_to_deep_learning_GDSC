"""NeuMF two-tower model for GDSC ln(IC50) prediction.

Architecture (as specified):
  bias branch : mu + b_cell(n_cell x 1) + b_drug(n_drug x 1), b initialised to 0
  GMF  branch : independent embeddings p_c(n_cell x 32), q_d(n_drug x 32),
                element-wise product kept at 32 dims
  MLP  branch : separate embeddings p'_c(n_cell x 64), q'_d(n_drug x 64),
                concat -> 128 -> 64 -> 32 -> 16, each layer BatchNorm+ReLU+Dropout(0.2)
                (final layer ReLU only)
  fusion      : concat[h_GMF(32); h_MLP(16)] -> Linear(48 -> 1), then add bias terms
"""

import torch
import torch.nn as nn


class NeuMF(nn.Module):
    def __init__(self, n_cells, n_drugs, gmf_dim=32, mlp_dim=64, dropout=0.2, mu=0.0):
        super().__init__()
        self.n_cells, self.n_drugs = n_cells, n_drugs

        # ---- bias branch -------------------------------------------------
        self.mu = nn.Parameter(torch.tensor(float(mu)), requires_grad=False)
        self.b_cell = nn.Embedding(n_cells, 1)
        self.b_drug = nn.Embedding(n_drugs, 1)
        nn.init.zeros_(self.b_cell.weight)
        nn.init.zeros_(self.b_drug.weight)

        # ---- GMF branch ---------------------------------------------------
        self.p_cell = nn.Embedding(n_cells, gmf_dim)
        self.q_drug = nn.Embedding(n_drugs, gmf_dim)

        # ---- MLP branch ---------------------------------------------------
        self.p_cell_mlp = nn.Embedding(n_cells, mlp_dim)
        self.q_drug_mlp = nn.Embedding(n_drugs, mlp_dim)

        for emb in (self.p_cell, self.q_drug, self.p_cell_mlp, self.q_drug_mlp):
            nn.init.normal_(emb.weight, std=0.01)

        self.mlp = nn.Sequential(
            nn.Linear(2 * mlp_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 16), nn.ReLU(),
        )

        # ---- fusion --------------------------------------------------------
        self.fusion = nn.Linear(gmf_dim + 16, 1)
        nn.init.zeros_(self.fusion.bias)

    def forward(self, cell_idx, drug_idx):
        h_gmf = self.p_cell(cell_idx) * self.q_drug(drug_idx)                 # (B, 32)
        h_mlp = self.mlp(torch.cat([self.p_cell_mlp(cell_idx),
                                    self.q_drug_mlp(drug_idx)], dim=1))       # (B, 16)
        interaction = self.fusion(torch.cat([h_gmf, h_mlp], dim=1)).squeeze(1)

        bias = self.mu + self.b_cell(cell_idx).squeeze(1) + self.b_drug(drug_idx).squeeze(1)
        return bias + interaction

    # ---- parameter groups: weight decay on embeddings only ------------------
    def param_groups(self, weight_decay=1e-5):
        emb = [self.p_cell.weight, self.q_drug.weight,
               self.p_cell_mlp.weight, self.q_drug_mlp.weight]
        emb_ids = {id(p) for p in emb}
        rest = [p for p in self.parameters()
                if p.requires_grad and id(p) not in emb_ids]
        return [{"params": emb, "weight_decay": weight_decay},
                {"params": rest, "weight_decay": 0.0}]

    # ---- cold-start embedding imputation -----------------------------------
    @torch.no_grad()
    def impute_cold_start(self, side, known_idx, groups):
        """Fill embeddings/bias of unseen entities with the mean over trained
        entities sharing the same group (TCGA_DESC for cells, TARGET_PATHWAY for
        drugs); fall back to the global mean over trained entities.

        side      : "cell" or "drug"
        known_idx : 1-D LongTensor of entity indices present in training
        groups    : list/array mapping entity index -> group label
        """
        if side == "cell":
            tables = [self.b_cell, self.p_cell, self.p_cell_mlp]
            n = self.n_cells
        else:
            tables = [self.b_drug, self.q_drug, self.q_drug_mlp]
            n = self.n_drugs

        known = set(int(i) for i in known_idx)
        unknown = [i for i in range(n) if i not in known]
        if not unknown:
            return 0, 0

        known_list = sorted(known)
        by_group = {}
        for i in known_list:
            by_group.setdefault(groups[i], []).append(i)

        n_group, n_global = 0, 0
        for i in unknown:
            peers = by_group.get(groups[i])
            if peers:
                src, n_group = peers, n_group + 1
            else:
                src, n_global = known_list, n_global + 1
            for t in tables:
                t.weight[i] = t.weight[src].mean(dim=0)
        return n_group, n_global
