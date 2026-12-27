"""NeuMF v2: the v1 two-tower model plus drug side information and drug dropout.

Changes against src/neumf.py (everything else is identical, same dims, same
bias/GMF/MLP/fusion structure):

  (2) drug side information
      A per-drug feature vector (putative_target multi-hot + unknown flag +
      pathway one-hot, see drug_features.py) is pushed through a small encoder
      and added to each drug representation:

          q_gmf  = keep * q_id_gmf  + W_gmf(h_side)
          q_mlp  = keep * q_id_mlp  + W_mlp(h_side)
          b_drug = keep * b_id_drug + w_bias(h_side)

      so a drug with no ID embedding worth anything (unseen, or dropped) still
      has a representation derived purely from its biology.

  (3) drug dropout
      During training, each distinct drug appearing in a batch is dropped with
      probability `drug_dropout`: its `keep` factor becomes 0, zeroing the ID
      embeddings and ID bias for every row of that drug in that batch, which
      forces the side-information path to carry the prediction. This simulates
      cold start at training time. Kept drugs are rescaled by 1/(1-p) in the
      usual inverted-dropout way so the expected ID contribution is unchanged.
      Dropping is per drug (not per row) so a drug is consistently cold within
      a batch.
"""

import torch
import torch.nn as nn


class NeuMFSide(nn.Module):
    def __init__(self, n_cells, n_drugs, drug_feat, gmf_dim=32, mlp_dim=64,
                 dropout=0.2, mu=0.0, side_hidden=64, drug_dropout=0.3):
        super().__init__()
        self.n_cells, self.n_drugs = n_cells, n_drugs
        self.drug_dropout = float(drug_dropout)

        self.register_buffer("drug_feat", torch.as_tensor(drug_feat, dtype=torch.float32))
        n_feat = self.drug_feat.shape[1]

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

        # ---- drug side-information encoder ---------------------------------
        self.side = nn.Sequential(
            nn.Linear(n_feat, side_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(side_hidden, side_hidden), nn.ReLU(),
        )
        self.side_gmf = nn.Linear(side_hidden, gmf_dim)
        self.side_mlp = nn.Linear(side_hidden, mlp_dim)
        self.side_bias = nn.Linear(side_hidden, 1)
        for lin in (self.side_gmf, self.side_mlp, self.side_bias):
            nn.init.normal_(lin.weight, std=0.01)
            nn.init.zeros_(lin.bias)

        self.mlp = nn.Sequential(
            nn.Linear(2 * mlp_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 16), nn.ReLU(),
        )

        # ---- fusion --------------------------------------------------------
        self.fusion = nn.Linear(gmf_dim + 16, 1)
        nn.init.zeros_(self.fusion.bias)

    # ---- (3) per-drug keep factor -------------------------------------------
    def _keep(self, drug_idx):
        """1.0 for every row, except rows of drugs dropped in this batch."""
        if not self.training or self.drug_dropout <= 0:
            return None
        uniq, inv = torch.unique(drug_idx, return_inverse=True)
        drop = torch.rand(uniq.shape[0], device=drug_idx.device) < self.drug_dropout
        keep = (~drop).float() / (1.0 - self.drug_dropout)
        return keep[inv].unsqueeze(1)

    def drug_parts(self, drug_idx, keep=None):
        h_side = self.side(self.drug_feat[drug_idx])
        q_gmf = self.side_gmf(h_side)
        q_mlp = self.side_mlp(h_side)
        b_drug = self.side_bias(h_side)

        id_gmf = self.q_drug(drug_idx)
        id_mlp = self.q_drug_mlp(drug_idx)
        id_b = self.b_drug(drug_idx)
        if keep is not None:
            id_gmf, id_mlp, id_b = id_gmf * keep, id_mlp * keep, id_b * keep
        return q_gmf + id_gmf, q_mlp + id_mlp, b_drug + id_b

    def forward(self, cell_idx, drug_idx):
        keep = self._keep(drug_idx)
        q_gmf, q_mlp, b_drug = self.drug_parts(drug_idx, keep)

        h_gmf = self.p_cell(cell_idx) * q_gmf                                  # (B, 32)
        h_mlp = self.mlp(torch.cat([self.p_cell_mlp(cell_idx), q_mlp], dim=1))  # (B, 16)
        interaction = self.fusion(torch.cat([h_gmf, h_mlp], dim=1)).squeeze(1)

        bias = self.mu + self.b_cell(cell_idx).squeeze(1) + b_drug.squeeze(1)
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

    # ---- cold start ---------------------------------------------------------
    @torch.no_grad()
    def impute_cold_start(self, side, known_idx, groups):
        """Cells: unchanged from v1 (group-mean imputation over TCGA_DESC).

        Drugs: the ID embedding of an unseen drug is set to zero, exactly the
        state the model was trained to cope with by drug dropout; its whole
        representation then comes from the side-information encoder. Returns
        (n_by_group, n_by_global) for cells and (0, n_zeroed) for drugs, to keep
        the v1 reporting shape.
        """
        if side == "cell":
            tables, n = [self.b_cell, self.p_cell, self.p_cell_mlp], self.n_cells
        else:
            tables, n = [self.b_drug, self.q_drug, self.q_drug_mlp], self.n_drugs

        known = {int(i) for i in known_idx}
        unknown = [i for i in range(n) if i not in known]
        if not unknown:
            return 0, 0

        if side == "drug":
            for i in unknown:
                for t in tables:
                    t.weight[i] = 0.0
            return 0, len(unknown)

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
