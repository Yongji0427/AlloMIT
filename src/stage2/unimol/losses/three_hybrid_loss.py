"""Joint contrastive/ranking objective used by the three-branch model.

The paper score-aggregation path retains the original sequence and pocket loss
terms. Do not replace this with a pocket-only objective when reproducing training.
Parameter names, weighting and numerical operations are preserved from the run.
"""

import math
import torch
import torch.nn.functional as F
from unicore.losses import UnicoreLoss, register_loss
from unicore import metrics
from . import lorentz as L
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
import numpy as np
from scipy import stats
from sklearn.metrics import top_k_accuracy_score
from rdkit.ML.Scoring.Scoring import CalcBEDROC


def build_known_conflict_mask(
    batch_list,
    uniprot_poc,
    uniprot_mol,
    pocket_lig_smiles,
    lig_smiles,
    ligand_keys,
    device,
):
    """Mask known cross-assay conflicts; all remaining cross-assay pairs are negatives."""
    mask = torch.zeros((len(batch_list), len(lig_smiles)), dtype=torch.bool, device=device)
    if uniprot_poc is not None and uniprot_mol is not None:
        for i in range(len(batch_list)):
            for j in range(len(lig_smiles)):
                if uniprot_poc[i] == uniprot_mol[j]:
                    mask[i, j] = True
    if pocket_lig_smiles is not None:
        for i in range(len(batch_list)):
            for j in range(len(lig_smiles)):
                if lig_smiles[j] in pocket_lig_smiles[i]:
                    mask[i, j] = True
    if ligand_keys is not None:
        for i, (start, end) in enumerate(batch_list):
            own_keys = set(ligand_keys[start:end])
            for j, ligand_key in enumerate(ligand_keys):
                if (j < start or j >= end) and ligand_key in own_keys:
                    mask[i, j] = True
    for i, (start, end) in enumerate(batch_list):
        mask[i, start:end] = False
    return mask


def calculate_bedroc(y_true, y_score, alpha):
    """
    Calculate BEDROC score.

    Parameters:
    - y_true: true binary labels (0 or 1)
    - y_score: predicted scores or probabilities
    - alpha: parameter controlling the degree of early retrieval emphasis

    Returns:
    - BEDROC score
    """

    # concate res_single and labels
    scores = np.expand_dims(y_score, axis=1)
    y_true = np.expand_dims(y_true, axis=1)
    scores = np.concatenate((scores, y_true), axis=1)
    # inverse sort scores based on first column
    scores = scores[scores[:, 0].argsort()[::-1]]
    bedroc = CalcBEDROC(scores, 1, alpha)
    return bedroc


def calculate_allosteric_one_to_many_metrics(
    logging_outputs,
    alpha_poc,
    alpha_prot,
):
    """Calculate fixed-pool, target-macro metrics independent of validation batches."""
    target_pocket = {}
    target_sequence = {}
    ligand_space = {}
    ligand_owner = {}

    for log in logging_outputs:
        pocket_rows = log.get("allosteric_pocket_space")
        sequence_rows = log.get("allosteric_sequence_space")
        ligand_rows = log.get("allosteric_ligand_space")
        target_names = log.get("allosteric_target_names")
        ligand_owners = log.get("allosteric_ligand_owners")
        ligand_keys = log.get("allosteric_ligand_keys")
        if pocket_rows is None:
            continue
        if not (
            len(target_names) == len(pocket_rows) == len(sequence_rows)
            and len(ligand_keys) == len(ligand_rows) == len(ligand_owners)
        ):
            raise RuntimeError("allosteric validation logging rows are inconsistent")
        for index, target in enumerate(target_names):
            target = str(target)
            if target not in target_pocket:
                target_pocket[target] = pocket_rows[index]
                target_sequence[target] = sequence_rows[index]
        for index, ligand_key in enumerate(ligand_keys):
            ligand_key = str(ligand_key)
            owner = str(ligand_owners[index])
            if ligand_key in ligand_owner and ligand_owner[ligand_key] != owner:
                raise RuntimeError(
                    "allosteric ligand has conflicting target owners: {} vs {} for {}".format(
                        ligand_owner[ligand_key], owner, ligand_key
                    )
                )
            if ligand_key not in ligand_space:
                ligand_space[ligand_key] = ligand_rows[index]
                ligand_owner[ligand_key] = owner

    target_names = sorted(target_pocket)
    ligand_keys = sorted(ligand_space)
    if not target_names or not ligand_keys:
        raise RuntimeError("allosteric validation requires targets and ligands")

    pocket_matrix = torch.stack([target_pocket[name] for name in target_names])
    sequence_matrix = torch.stack([target_sequence[name] for name in target_names])
    ligand_matrix = torch.stack([ligand_space[key] for key in ligand_keys])
    score_matrix = (
        (
            float(alpha_poc) * torch.matmul(pocket_matrix, ligand_matrix.T)
            + float(alpha_prot) * torch.matmul(sequence_matrix, ligand_matrix.T)
        )
        .float()
        .cpu()
        .numpy()
    )
    owners = np.asarray([ligand_owner[key] for key in ligand_keys], dtype=object)

    per_target = {}
    for index, target in enumerate(target_names):
        labels = (owners == target).astype(np.float32)
        positive_count = int(labels.sum())
        negative_count = int(len(labels) - positive_count)
        if positive_count == 0 or negative_count == 0:
            raise RuntimeError(
                "allosteric validation target {} requires positives and cross-target decoys".format(
                    target
                )
            )
        per_target[target] = {
            "bedroc": float(calculate_bedroc(labels, score_matrix[index], 80.5)),
            "auc": float(roc_auc_score(labels, score_matrix[index])),
        }

    return {
        "bedroc": float(np.mean([item["bedroc"] for item in per_target.values()])),
        "auc": float(np.mean([item["auc"] for item in per_target.values()])),
        "target_count": len(target_names),
        "per_target": per_target,
    }


@register_loss("three_hybrid_loss")
class ThreeHybridLoss(UnicoreLoss):
    def __init__(self, task):
        super().__init__(task)
        args = task.args
        self.args = args
        self.eta = float(args.aperture_eta)
        self.alpha_poc = float(getattr(args, "alpha_poc", 1.0))
        self.alpha_prot = float(getattr(args, "alpha_prot", 1.0))
        self.chl_r0 = float(args.chl_r0)
        self.chl_dr = float(args.chl_dr)
        self.chl_eta0 = float(args.chl_eta0)
        self.chl_deta = float(args.chl_deta)
        self.lambda_rad = float(args.lambda_rad)
        self.lambda_ang = float(args.lambda_ang)
        self.gamma_chl = float(args.gamma_chl)
        self.bounds = torch.tensor(args.hbce_bounds, dtype=torch.float32)
        self.lambda_angu = float(getattr(args, "lambda_angu", 0.10))
        self.lambda_het = float(getattr(args, "lambda_het", 0.10))
        self.contras_weight = float(getattr(args, "contras_weight", 0.5))
        self.mol_weight = float(getattr(args, "mol_weight", 1.0))
        self.rank_weight = float(getattr(args, "rank_weight", 0.5))
        self.p3_early_enrichment_loss = bool(getattr(args, "p3_early_enrichment_loss", False))
        self.p3_hard_negative_k = int(getattr(args, "p3_hard_negative_k", 8))
        self.p3_hard_negative_margin = float(getattr(args, "p3_hard_negative_margin", 0.0))
        self.p3_weak_anchor_weight = float(getattr(args, "p3_weak_anchor_weight", 0.25))

    def forward(self, model, sample, reduce=True, fix_encoder=False):
        pocket_only = bool(getattr(self.args, "pocket_only_finetune", False))
        # The sequence-only baseline uses a protein representation in place of a pocket.
        protein_only = bool(getattr(self.args, "protein_only_finetune", False))
        p3_multi_pocket = bool(getattr(self.args, "p3_multi_pocket", False))
        ligand_score_aggregation = bool(getattr(self.args, "p3_ligand_score_aggregation", False))
        if ligand_score_aggregation and not p3_multi_pocket:
            raise ValueError("ligand score aggregation requires P3 multi-pocket input")
        if pocket_only and protein_only:
            raise ValueError("pocket-only and protein-only modes are mutually exclusive")
        if pocket_only:
            h_poc, h_mol = model.pocket_mol_forward(
                **sample["pocket"]["net_input"],
                **sample["lig"]["net_input"],
            )
            h_prot = None
        elif protein_only:
            h_prot, h_mol = model.protein_mol_forward(
                **sample["lig"]["net_input"],
                protein_sequences=sample["protein"],
            )
            h_poc = None
        else:
            h_prot, h_poc, h_mol = model(
                **sample["pocket"]["net_input"],
                **sample["lig"]["net_input"],
                protein_sequences=sample["protein"],
                features_only=True,
                fix_encoder=fix_encoder,
                is_train=self.training,
            )
        B = h_mol.size(0)
        κ = model.curv.exp().detach()
        logit_scale = model.logit_scale.exp().detach()
        pocket_fusion_scale, sequence_fusion_scale = model.p3_fusion_scales()
        pocket_logit_scale = logit_scale * pocket_fusion_scale
        sequence_logit_scale = logit_scale * sequence_fusion_scale

        # ====== 2) Cone-Hierarchy Loss ======
        poc_space = None if ligand_score_aggregation else h_poc
        # Use the active representation for the cone loss and rank correlation.
        prot_space = h_prot if h_prot is not None else None
        lig_space = h_mol
        cone_space = prot_space if (protein_only or ligand_score_aggregation) else poc_space
        poc_idx = []
        for i, (s, e) in enumerate(sample["batch_list"]):
            poc_idx += [i] * (e - s)
        poc_idx = torch.tensor(poc_idx, device=cone_space.device)

        cone_sel = cone_space[poc_idx]
        dist_mat = L.pairwise_dist(cone_sel, lig_space, curv=κ)
        dist = dist_mat.diagonal()
        device = dist.device
        phi = L.oxy_angle(lig_space, cone_space[poc_idx], curv=κ)
        omega = L.half_aperture(cone_space[poc_idx], curv=κ)
        act_flat = torch.tensor(
            [x for sub in sample["act_list"] for x in sub],
            device=cone_space.device,
            dtype=torch.float32,
        )
        bounds = self.bounds.to(cone_space.device)
        bucket = torch.bucketize(act_flat, bounds)
        r_k = self.chl_r0 + bucket.float() * self.chl_dr
        eta_k = self.chl_eta0 - bucket.float() * self.chl_deta
        Nl = dist.size(0)
        L_rad = F.relu(dist - r_k).sum() / math.sqrt(Nl)
        L_ang = F.relu(phi - eta_k * omega).sum() / math.sqrt(Nl)
        loss_cone = self.lambda_rad * L_rad + self.lambda_ang * L_ang
        m_margin = 0.15
        R_ang = F.relu(phi - eta_k * omega + m_margin).sum() / math.sqrt(Nl)
        R_het = torch.zeros(1, device=device)
        cnt_het = 0
        β = 80.5
        offset = 0
        for i_poc, (s, e) in enumerate(sample["batch_list"]):
            L_i = e - s
            if L_i < 1:
                continue

            d_i = dist[offset : offset + L_i].detach()
            rank = (d_i.unsqueeze(0) < d_i.unsqueeze(1)).float().sum(1) + 1
            w = torch.exp(-β * (rank - 1) / L_i)
            cone_logit_scale = sequence_logit_scale if protein_only else pocket_logit_scale
            logits_row = torch.matmul(cone_space[i_poc : i_poc + 1], lig_space.T) * cone_logit_scale
            row_probs = F.softmax(logits_row[0, s:e], dim=-1)
            pos_mask = act_flat[offset : offset + L_i] < 5
            if pos_mask.any():
                R_het += -(w[pos_mask] * row_probs[pos_mask].log()).sum() / (
                    w[pos_mask].sum() + 1e-9
                )
                cnt_het += 1
            offset += L_i
        R_het = R_het / max(cnt_het, 1)
        loss_reg = self.lambda_het * R_het + self.lambda_angu * R_ang

        loss_dict_poc = None
        if h_poc is not None:
            if ligand_score_aggregation and self.p3_early_enrichment_loss:
                raise ValueError(
                    "ligand score aggregation currently uses the HCC/ranking objective"
                )
            if self.p3_early_enrichment_loss:
                if not p3_multi_pocket:
                    raise ValueError("P3 early-enrichment loss requires --p3-multi-pocket")
                loss_dict_poc = self.compute_p3_early_enrichment_loss(
                    emb_poc=h_poc,
                    emb_mol=h_mol,
                    batch_list=sample["batch_list"],
                    act_list=sample["act_list"],
                    uniprot_poc=sample.get("uniprot_list"),
                    uniprot_mol=sample.get("lig_uniprot_list"),
                    pocket_lig_smiles=sample.get("pocket_lig_smiles"),
                    lig_smiles=sample["lig"]["smi_name"],
                    ligand_keys=sample.get("ligand_key_list"),
                    logit_scale=pocket_logit_scale,
                )
            elif ligand_score_aggregation:
                loss_dict_poc = self.compute_hcc_logits_official_style(
                    logits=h_poc * pocket_logit_scale,
                    batch_list=sample["batch_list"],
                    act_list=sample["act_list"],
                    uniprot_poc=sample.get("uniprot_list"),
                    uniprot_mol=sample.get("lig_uniprot_list"),
                    pocket_lig_smiles=sample.get("pocket_lig_smiles"),
                    lig_smiles=sample["lig"]["smi_name"],
                    ligand_keys=sample.get("ligand_key_list"),
                )
            else:
                loss_dict_poc = self.compute_hcc_pair_official_style(
                    emb_poc=h_poc,
                    emb_mol=h_mol,
                    batch_list=sample["batch_list"],
                    act_list=sample["act_list"],
                    uniprot_poc=sample.get("uniprot_list"),
                    uniprot_mol=sample.get("lig_uniprot_list"),
                    pocket_lig_smiles=sample.get("pocket_lig_smiles"),
                    lig_smiles=sample["lig"]["smi_name"],
                    ligand_keys=sample.get("ligand_key_list"),
                    logit_scale=pocket_logit_scale,
                )

        loss_dict_prot = None
        if not pocket_only and not self.p3_early_enrichment_loss:
            loss_dict_prot = self.compute_hcc_pair_official_style(
                emb_poc=h_prot,
                emb_mol=h_mol,
                batch_list=sample["batch_list"],
                act_list=sample["act_list"],
                uniprot_poc=sample.get("uniprot_list"),
                uniprot_mol=sample.get("lig_uniprot_list"),
                pocket_lig_smiles=sample.get("pocket_lig_smiles"),
                lig_smiles=sample["lig"]["smi_name"],
                ligand_keys=sample.get("ligand_key_list"),
                logit_scale=sequence_logit_scale,
            )

        if self.p3_early_enrichment_loss:
            loss_hcc = loss_dict_poc["loss"]
            total_loss = loss_hcc
        else:
            loss_hcc = torch.zeros((), device=h_mol.device)
            if loss_dict_poc is not None:
                loss_hcc = loss_hcc + self.alpha_poc * loss_dict_poc["loss"]
            if loss_dict_prot is not None:
                loss_hcc = loss_hcc + self.alpha_prot * loss_dict_prot["loss"]
            total_loss = loss_hcc + self.gamma_chl * loss_cone + loss_reg

        if self.training:
            logging_output = {
                "loss": total_loss.data,
                "sample_size": B,
                "R_ang": R_ang.item(),
                "R_het": R_het.item(),
                "loss_cone": loss_cone.item(),
                "loss_hcc_poc": 0.0 if loss_dict_poc is None else loss_dict_poc["loss"].item(),
                "loss_poc_pocket": (
                    0.0 if loss_dict_poc is None else loss_dict_poc["loss_pocket"].item()
                ),
                "loss_poc_mol": 0.0 if loss_dict_poc is None else loss_dict_poc["loss_mol"].item(),
                "loss_poc_mol_weighted": (
                    0.0 if loss_dict_poc is None else loss_dict_poc["loss_mol_weighted"].item()
                ),
                "loss_poc_rank": (
                    0.0 if loss_dict_poc is None else loss_dict_poc["loss_rank"].item()
                ),
                "loss_hcc_prot": 0.0 if loss_dict_prot is None else loss_dict_prot["loss"].item(),
                "loss_prot_pocket": (
                    0.0 if loss_dict_prot is None else loss_dict_prot["loss_pocket"].item()
                ),
                "loss_prot_mol": (
                    0.0 if loss_dict_prot is None else loss_dict_prot["loss_mol"].item()
                ),
                "loss_prot_mol_weighted": (
                    0.0 if loss_dict_prot is None else loss_dict_prot["loss_mol_weighted"].item()
                ),
                "loss_prot_rank": (
                    0.0 if loss_dict_prot is None else loss_dict_prot["loss_rank"].item()
                ),
                "batch_bags": len(sample["batch_list"]),
                "unique_targets": len(set(sample.get("uniprot_name_list", []))),
                "poc_mol_active_anchors": (
                    0 if loss_dict_poc is None else loss_dict_poc["loss_mol_active_anchors"]
                ),
                "p3_hard_negative_pairs": (
                    0 if loss_dict_poc is None else loss_dict_poc.get("hard_negative_pairs", 0)
                ),
                "p3_hard_negative_k_used_min": (
                    0 if loss_dict_poc is None else loss_dict_poc.get("hard_negative_k_used_min", 0)
                ),
                "p3_hard_negative_k_used_max": (
                    0 if loss_dict_poc is None else loss_dict_poc.get("hard_negative_k_used_max", 0)
                ),
                "p3_weak_anchors": (
                    0 if loss_dict_poc is None else loss_dict_poc.get("weak_anchors", 0)
                ),
                "poc_mol_legal_negatives_min": (
                    0 if loss_dict_poc is None else loss_dict_poc["loss_mol_legal_negatives_min"]
                ),
                "poc_mol_legal_negatives_max": (
                    0 if loss_dict_poc is None else loss_dict_poc["loss_mol_legal_negatives_max"]
                ),
            }
        else:
            if sample.get("evaluation_kind") == "allosteric_one_to_many":
                if poc_space is None or prot_space is None:
                    raise RuntimeError(
                        "allosteric one-to-many validation requires pocket and sequence branches"
                    )
                logging_output = {
                    "loss": total_loss.detach(),
                    "sample_size": B,
                    "allosteric_pocket_space": (poc_space * pocket_fusion_scale)
                    .detach()
                    .float()
                    .cpu(),
                    "allosteric_sequence_space": (prot_space * sequence_fusion_scale)
                    .detach()
                    .float()
                    .cpu(),
                    "allosteric_ligand_space": lig_space.detach().float().cpu(),
                    "allosteric_target_names": sample["uniprot_name_list"],
                    "allosteric_ligand_owners": sample["lig_uniprot_name_list"],
                    "allosteric_ligand_keys": sample["ligand_key_list"],
                }
                return total_loss, B, logging_output
            if (
                bool(getattr(self.args, "p3_joint_pocket_sequence_peft", False))
                and sample.get("evaluation_kind") == "asd"
            ):
                corr_pocket_sum = 0.0
                corr_sequence_sum = 0.0
                corr_count = 0
                for i, (start, end) in enumerate(sample["batch_list"]):
                    acts = np.asarray(sample["act_list"][i], dtype=np.float64)
                    if len(acts) < 3:
                        continue
                    pocket_scores = (
                        (
                            pocket_fusion_scale
                            * torch.matmul(poc_space[i : i + 1], lig_space[start:end].T)
                        )
                        .detach()
                        .float()
                        .cpu()
                        .numpy()[0]
                    )
                    sequence_scores = (
                        (
                            sequence_fusion_scale
                            * torch.matmul(prot_space[i : i + 1], lig_space[start:end].T)
                        )
                        .detach()
                        .float()
                        .cpu()
                        .numpy()[0]
                    )
                    corr_pocket = float(stats.spearmanr(acts, pocket_scores).statistic)
                    corr_sequence = float(stats.spearmanr(acts, sequence_scores).statistic)
                    corr_pocket_sum += 0.0 if math.isnan(corr_pocket) else corr_pocket
                    corr_sequence_sum += 0.0 if math.isnan(corr_sequence) else corr_sequence
                    corr_count += 1
                logging_output = {
                    "loss": total_loss.detach(),
                    "sample_size": B,
                    "asd_spearman_pocket_sum": corr_pocket_sum,
                    "asd_spearman_sequence_sum": corr_sequence_sum,
                    "asd_spearman_count": corr_count,
                    "known_conflict_masked_pairs": loss_dict_poc["known_conflict_masked_pairs"],
                }
                return total_loss, B, logging_output
            if (
                pocket_only
                or protein_only
                or (p3_multi_pocket and sample.get("evaluation_kind") != "casf")
            ):
                corr_sum = 0.0
                corr_count = 0
                for i, (start, end) in enumerate(sample["batch_list"]):
                    acts = np.asarray(sample["act_list"][i], dtype=np.float64)
                    if p3_multi_pocket:
                        scores = self.alpha_poc * pocket_fusion_scale * torch.matmul(
                            poc_space[i : i + 1], lig_space[start:end].T
                        ) + self.alpha_prot * sequence_fusion_scale * torch.matmul(
                            prot_space[i : i + 1], lig_space[start:end].T
                        )
                    else:
                        score_space = prot_space if protein_only else poc_space
                        scores = torch.matmul(score_space[i : i + 1], lig_space[start:end].T)
                    scores = scores.detach().float().cpu().numpy()[0]
                    if len(acts) >= 3:
                        corr = float(stats.spearmanr(acts, scores).statistic)
                        corr_sum += 0.0 if math.isnan(corr) else corr
                        corr_count += 1
                if p3_multi_pocket:
                    valid_ranking_loss = (
                        self.alpha_poc * loss_dict_poc["loss_rank"].detach()
                        + self.alpha_prot * loss_dict_prot["loss_rank"].detach()
                    )
                else:
                    valid_ranking_loss = (
                        loss_dict_prot["loss_rank"].detach()
                        if protein_only
                        else loss_dict_poc["loss_rank"].detach()
                    )
                logging_output = {
                    "loss": total_loss.detach(),
                    "sample_size": B,
                    "valid_spearman_sum": corr_sum,
                    "valid_spearman_count": corr_count,
                    "valid_ranking_loss": valid_ranking_loss,
                }
                return total_loss, B, logging_output
            sim_masked = loss_dict_poc["sim_masked"].detach()
            sample_size = B
            targets = torch.arange(sample_size, dtype=torch.long, device=sim_masked.device)
            probs = F.softmax(sim_masked[:, :sample_size].float(), dim=-1)
            logging_output = {
                "loss": torch.tensor(0.0, device=sim_masked.device),
                "prob": probs.data,
                "target": targets,
                "smi_name": sample["lig"]["smi_name"],
                "sample_size": sample_size,
            }

        return total_loss, B, logging_output

    def compute_hcc_pair_official_style(
        self,
        emb_poc,
        emb_mol,
        batch_list,
        act_list,
        uniprot_poc,
        uniprot_mol,
        pocket_lig_smiles,
        lig_smiles,
        ligand_keys,
        logit_scale,
    ):
        # exp_map0 is shape-preserving. Use the same complete 128-D
        # representation here as formal virtual-screening inference.
        logits = torch.matmul(emb_poc, emb_mol.T) * logit_scale
        return self.compute_hcc_logits_official_style(
            logits=logits,
            batch_list=batch_list,
            act_list=act_list,
            uniprot_poc=uniprot_poc,
            uniprot_mol=uniprot_mol,
            pocket_lig_smiles=pocket_lig_smiles,
            lig_smiles=lig_smiles,
            ligand_keys=ligand_keys,
        )

    def compute_hcc_logits_official_style(
        self,
        logits,
        batch_list,
        act_list,
        uniprot_poc,
        uniprot_mol,
        pocket_lig_smiles,
        lig_smiles,
        ligand_keys,
    ):
        """Apply the unchanged HCC/ranking objective to a supplied score matrix."""
        if logits.ndim != 2 or logits.size(0) != len(batch_list):
            raise ValueError("HCC logits must have shape [num_targets, num_ligands]")
        B = logits.size(0)
        mask = build_known_conflict_mask(
            batch_list=batch_list,
            uniprot_poc=uniprot_poc,
            uniprot_mol=uniprot_mol,
            pocket_lig_smiles=pocket_lig_smiles,
            lig_smiles=lig_smiles,
            ligand_keys=ligand_keys,
            device=logits.device,
        )

        minus_inf = torch.finfo(logits.dtype).min
        sim_masked = logits.masked_fill(mask, minus_inf)
        loss_mol_list, loss_rank_list = [], []
        legal_negative_counts = []
        for i in range(B):
            s, e = batch_list[i]
            acts = act_list[i]
            L_i = e - s
            out_i = sim_masked[i, s:e]
            for k in range(s, e):
                # Measurements below 5 stay in the assay but cannot serve as ligand anchors.
                if L_i > 1 and acts[k - s] < 5:
                    continue
                # HypSeek's official code initializes every position to -inf and
                # then restores only k.  Its softmax therefore contains one class,
                # so -log p(k) is identically zero.  Keep known-conflict masking,
                # exclude the anchor's own bag, and retain legal cross-bag negatives.
                anchor_mask = mask[i].clone()
                anchor_mask[s:e] = True
                anchor_mask[k] = False
                legal_negative_count = int((~anchor_mask).sum().item()) - 1
                if legal_negative_count <= 0:
                    continue
                anchor_logits = logits[i].masked_fill(anchor_mask, minus_inf)
                lprobs = F.log_softmax(anchor_logits, dim=-1)
                loss_mol_list.append(-lprobs[k] / math.sqrt(L_i))
                legal_negative_counts.append(legal_negative_count)
            if L_i > 2:
                for k_rel in range(L_i - 1):
                    m = torch.zeros_like(out_i)
                    for idx in range(L_i):
                        if idx == k_rel:
                            continue
                        if acts[k_rel] - math.log10(3) <= acts[idx]:
                            m[idx] = minus_inf
                    lprobs_rank = F.log_softmax(m + out_i, dim=-1)
                    loss_rank_list.append(
                        -lprobs_rank[k_rel] / (math.log(k_rel + 2) * math.sqrt(L_i))
                    )

        loss_mol = (
            torch.stack(loss_mol_list).sum()
            if loss_mol_list
            else torch.tensor(0.0, device=logits.device)
        )
        loss_rank = (
            torch.stack(loss_rank_list).sum()
            if loss_rank_list
            else torch.tensor(0.0, device=logits.device)
        )
        net_T = sim_masked.T
        lprobs_pocket_all = F.log_softmax(net_T, dim=-1)

        idx2poc = []
        for i, (s, e) in enumerate(batch_list):
            idx2poc += [i] * (e - s)
        targets = torch.tensor(idx2poc, dtype=torch.long, device=logits.device)

        loss_pocket_list = []
        for i, (s, e) in enumerate(batch_list):
            L_i = e - s
            if L_i == 0:
                continue
            rows = list(range(s, e))
            lprobs_sub = lprobs_pocket_all[rows]
            targ_sub = targets[rows]
            loss_tmp = F.nll_loss(lprobs_sub, targ_sub, reduction="none")
            loss_pocket_list.append(loss_tmp.sum() / math.sqrt(L_i))

        loss_pocket = (
            torch.stack(loss_pocket_list).sum()
            if loss_pocket_list
            else torch.tensor(0.0, device=logits.device)
        )

        # Keep the corrected target-to-ligand objective, but expose
        # its scale independently because it is much larger than loss_rank in
        # the fixed implementation.
        loss_mol_weighted = self.mol_weight * loss_mol
        loss_contrastive = loss_pocket + loss_mol_weighted
        total = self.contras_weight * loss_contrastive + self.rank_weight * loss_rank

        return {
            "loss": total,
            "loss_contrastive": loss_contrastive,
            "loss_pocket": loss_pocket,
            "loss_mol": loss_mol,
            "loss_mol_weighted": loss_mol_weighted,
            "loss_rank": loss_rank,
            "sim_masked": sim_masked,
            "known_conflict_masked_pairs": int(mask.sum().item()),
            "loss_mol_active_anchors": len(loss_mol_list),
            "loss_mol_legal_negatives_min": (
                min(legal_negative_counts) if legal_negative_counts else 0
            ),
            "loss_mol_legal_negatives_max": (
                max(legal_negative_counts) if legal_negative_counts else 0
            ),
        }

    def compute_p3_early_enrichment_loss(
        self,
        emb_poc,
        emb_mol,
        batch_list,
        act_list,
        uniprot_poc,
        uniprot_mol,
        pocket_lig_smiles,
        lig_smiles,
        ligand_keys,
        logit_scale,
    ):
        """Push each target's ligands above its hardest legal retrieval backgrounds."""
        if self.p3_hard_negative_k <= 0:
            raise ValueError("--p3-hard-negative-k must be positive")
        if not 0.0 <= self.p3_weak_anchor_weight <= 1.0:
            raise ValueError("--p3-weak-anchor-weight must be in [0, 1]")

        logits = torch.matmul(emb_poc, emb_mol.T) * logit_scale
        mask = build_known_conflict_mask(
            batch_list=batch_list,
            uniprot_poc=uniprot_poc,
            uniprot_mol=uniprot_mol,
            pocket_lig_smiles=pocket_lig_smiles,
            lig_smiles=lig_smiles,
            ligand_keys=ligand_keys,
            device=logits.device,
        )
        hard_target_losses = []
        rank_target_losses = []
        legal_negative_counts = []
        hard_negative_counts = []
        hard_negative_pairs = 0
        active_anchors = 0
        weak_anchors = 0
        activity_margin = math.log10(3.0)

        for target_index, (start, end) in enumerate(batch_list):
            own_scores = logits[target_index, start:end]
            acts = torch.as_tensor(act_list[target_index], device=logits.device, dtype=logits.dtype)
            legal_mask = ~mask[target_index]
            legal_mask[start:end] = False
            legal_scores = logits[target_index, legal_mask]
            legal_negative_counts.append(int(legal_scores.numel()))
            if legal_scores.numel():
                hard_k = min(self.p3_hard_negative_k, int(legal_scores.numel()))
                hard_scores = torch.topk(legal_scores, k=hard_k).values
                anchor_weights = torch.where(
                    acts >= 5.0,
                    torch.ones_like(acts),
                    torch.full_like(acts, self.p3_weak_anchor_weight),
                )
                per_anchor = F.softplus(
                    self.p3_hard_negative_margin
                    + hard_scores.unsqueeze(0)
                    - own_scores.unsqueeze(1)
                ).mean(dim=1)
                hard_target_losses.append(
                    (per_anchor * anchor_weights).sum()
                    / anchor_weights.sum().clamp_min(torch.finfo(logits.dtype).eps)
                )
                hard_negative_counts.append(hard_k)
                hard_negative_pairs += int(own_scores.numel()) * hard_k
                active_anchors += int((acts >= 5.0).sum().item())
                weak_anchors += int((acts < 5.0).sum().item())

            activity_gap = acts[:, None] - acts[None, :]
            rank_mask = activity_gap >= activity_margin
            if rank_mask.any():
                descending_order = torch.argsort(acts, descending=True)
                ranks = torch.empty_like(descending_order)
                ranks[descending_order] = torch.arange(
                    len(acts), device=acts.device, dtype=descending_order.dtype
                )
                anchor_weights = 1.0 / torch.log2(ranks.to(logits.dtype) + 2.0)
                pair_losses = F.softplus(own_scores[None, :] - own_scores[:, None])
                pair_weights = anchor_weights[:, None].expand_as(pair_losses)
                rank_target_losses.append(
                    (pair_losses[rank_mask] * pair_weights[rank_mask]).sum()
                    / pair_weights[rank_mask].sum()
                )

        zero = logits.sum() * 0.0
        hard_loss = torch.stack(hard_target_losses).mean() if hard_target_losses else zero
        rank_loss = torch.stack(rank_target_losses).mean() if rank_target_losses else zero
        total = hard_loss + self.rank_weight * rank_loss
        return {
            "loss": total,
            "loss_contrastive": hard_loss,
            "loss_pocket": hard_loss,
            "loss_mol": zero,
            "loss_mol_weighted": zero,
            "loss_rank": rank_loss,
            "sim_masked": logits.masked_fill(mask, torch.finfo(logits.dtype).min),
            "known_conflict_masked_pairs": int(mask.sum().item()),
            "loss_mol_active_anchors": active_anchors,
            "loss_mol_legal_negatives_min": (
                min(legal_negative_counts) if legal_negative_counts else 0
            ),
            "loss_mol_legal_negatives_max": (
                max(legal_negative_counts) if legal_negative_counts else 0
            ),
            "hard_negative_pairs": hard_negative_pairs,
            "hard_negative_k_used_min": min(hard_negative_counts) if hard_negative_counts else 0,
            "hard_negative_k_used_max": max(hard_negative_counts) if hard_negative_counts else 0,
            "weak_anchors": weak_anchors,
        }

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid", args=None):
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)
        if sample_size == 0:
            return

        metrics.log_scalar("loss", loss_sum / sample_size, sample_size, round=3)

        allosteric_logs = [
            log for log in logging_outputs if log.get("allosteric_pocket_space") is not None
        ]
        if allosteric_logs:
            result = calculate_allosteric_one_to_many_metrics(
                allosteric_logs,
                alpha_poc=getattr(args, "alpha_poc", 1.0),
                alpha_prot=getattr(args, "alpha_prot", 1.0),
            )
            metrics.log_scalar(
                "valid_bedroc",
                result["bedroc"],
                result["target_count"],
                round=6,
            )
            metrics.log_scalar(
                "valid_allo_auc",
                result["auc"],
                result["target_count"],
                round=6,
            )
            for target, target_result in sorted(result["per_target"].items()):
                metrics.log_scalar(
                    "valid_bedroc_{}".format(target),
                    target_result["bedroc"],
                    1,
                    round=6,
                )
            return

        asd_spearman_count = sum(log.get("asd_spearman_count", 0) for log in logging_outputs)
        if asd_spearman_count:
            metrics.log_scalar(
                "asd_valid_spearman_pocket",
                sum(log.get("asd_spearman_pocket_sum", 0.0) for log in logging_outputs)
                / asd_spearman_count,
                asd_spearman_count,
                round=6,
            )
            metrics.log_scalar(
                "asd_valid_spearman_sequence",
                sum(log.get("asd_spearman_sequence_sum", 0.0) for log in logging_outputs)
                / asd_spearman_count,
                asd_spearman_count,
                round=6,
            )
            return

        spearman_count = sum(log.get("valid_spearman_count", 0) for log in logging_outputs)
        if spearman_count:
            spearman_sum = sum(log.get("valid_spearman_sum", 0.0) for log in logging_outputs)
            ranking_loss = sum(log.get("valid_ranking_loss", 0.0) for log in logging_outputs)
            metrics.log_scalar(
                "valid_spearman", spearman_sum / spearman_count, spearman_count, round=6
            )
            metrics.log_scalar(
                "valid_ranking_loss", ranking_loss / spearman_count, spearman_count, round=6
            )
            return

        if "train" in split:
            val_hcl = sum(log.get("loss_cone", 0) for log in logging_outputs)
            if val_hcl != 0:
                metrics.log_scalar("loss_cone", val_hcl / sample_size, sample_size, round=3)

            for key in ["R_ang", "R_het"]:
                val = sum(log.get(key, 0) for log in logging_outputs)
                if val != 0:
                    metrics.log_scalar(key, val / sample_size, sample_size, round=3)

            val_hcc_poc = sum(log.get("loss_hcc_poc", 0) for log in logging_outputs)
            if val_hcc_poc != 0:
                metrics.log_scalar("loss_hcc_poc", val_hcc_poc / sample_size, sample_size, round=3)
            for key in [
                "loss_poc_pocket",
                "loss_poc_mol",
                "loss_poc_mol_weighted",
                "loss_poc_rank",
            ]:
                val = sum(log.get(key, 0) for log in logging_outputs)
                if val != 0:
                    metrics.log_scalar(key, val / sample_size, sample_size, round=3)

            val_hcc_prot = sum(log.get("loss_hcc_prot", 0) for log in logging_outputs)
            if val_hcc_prot != 0:
                metrics.log_scalar(
                    "loss_hcc_prot", val_hcc_prot / sample_size, sample_size, round=3
                )
            for key in [
                "loss_prot_pocket",
                "loss_prot_mol",
                "loss_prot_mol_weighted",
                "loss_prot_rank",
            ]:
                val = sum(log.get(key, 0) for log in logging_outputs)
                if val != 0:
                    metrics.log_scalar(key, val / sample_size, sample_size, round=3)

            for key in [
                "batch_bags",
                "unique_targets",
                "poc_mol_active_anchors",
                "poc_mol_legal_negatives_min",
                "poc_mol_legal_negatives_max",
                "p3_hard_negative_pairs",
                "p3_hard_negative_k_used_min",
                "p3_hard_negative_k_used_max",
                "p3_weak_anchors",
            ]:
                val = sum(log.get(key, 0) for log in logging_outputs)
                metrics.log_scalar(key, val / len(logging_outputs), len(logging_outputs), round=3)

            return

        valid_set = args.valid_set
        split_method = getattr(args, "split_method", "")

        if valid_set in ["FEP", "TIME", "TYK2", "OOD", "DEMO"]:
            return

        acc_sum = 0
        prob_list, tgt_list = [], []
        for log in logging_outputs:
            prob = log.get("prob")
            tgt = log.get("target")
            if prob is None or tgt is None:
                continue
            acc_sum += (prob.argmax(dim=-1) == tgt).sum().item()
            prob_list.append(prob)
            tgt_list.append(tgt)

        if len(prob_list) == 0:
            return
        if len(prob_list) > 1:
            prob_list = prob_list[:-1]
            tgt_list = tgt_list[:-1]

        probs = torch.cat(prob_list, dim=0)
        targets = torch.cat(tgt_list, dim=0)

        metrics.log_scalar(f"{split}_acc", acc_sum / sample_size, sample_size, round=3)
        metrics.log_scalar(
            "valid_neg_loss", -(loss_sum / sample_size) / math.log(2), sample_size, round=3
        )
        split_method = args.split_method
        if "train" in split:
            for key in ["loss_mol", "loss_pocket", "loss_rank"]:
                loss_sum = sum(log.get(key, 0) for log in logging_outputs)
                metrics.log_scalar(key, loss_sum / sample_size, sample_size, round=3)
        elif valid_set in ["FEP", "TIME", "TYK2", "OOD", "DEMO"]:
            corrs = []
            pearsons = []
            r2s = []
            res_dict = {}
            info_dict = {}
            for log in logging_outputs:
                logit_output = log["logit_output"].detach().cpu().numpy()
                true_act = log["act_list"]
                lig_smi = log["smi_name"]
                for i, (assay_id, span, acts) in enumerate(
                    zip(log["assay_id_list"], log["batch_list"], true_act)
                ):
                    acts = np.array(acts)
                    if len(acts) >= 3:
                        pred_score = logit_output[i, span[0] : span[1]]
                        corr = stats.spearmanr(acts, pred_score).statistic
                        pearson = stats.pearsonr(acts, pred_score).statistic
                        if math.isnan(corr):
                            corr = 0.0
                        if math.isnan(pearson):
                            pearson = 0.0
                        assay_smi = lig_smi[span[0] : span[1]]
                        res_dict[assay_id] = {
                            "assay_id": assay_id,
                            "pred": [round(x, 3) for x in pred_score.tolist()],
                            "exp": [round(x, 3) for x in acts.tolist()],
                            "spearmanr": corr,
                            "pearson": pearson,
                        }
                        info_dict[assay_id] = {
                            "assay_id": assay_id,
                            "smiles": assay_smi,
                        }
                        corrs.append(corr)
                        pearsons.append(pearson)
                        r2s.append(max(pearson, 0) ** 2)

            metrics.log_scalar(f"{split}_mean_corr", np.mean(corrs), sample_size, round=3)
            metrics.log_scalar(f"{split}_mean_pearson", np.mean(pearsons), sample_size, round=3)
            metrics.log_scalar(f"{split}_mean_r2", np.mean(r2s), sample_size, round=3)
            sup_num = float(args.sup_num)
            if args.sup_num > 1:
                sup_num = int(args.sup_num)

            import os

            rank = int(os.environ["LOCAL_RANK"])
            if rank == 0 and args.few_shot:
                if args.results_path.endswith(".jsonl"):
                    write_file = args.results_path
                else:
                    write_file = (
                        f"{args.results_path}/{split_method}_{args.seed}_sup{sup_num}.jsonl"
                    )
                    if args.active_learning_resfile != "":
                        write_file = f"{args.results_path}/{args.active_learning_resfile}"
                import os

                if not os.path.exists(write_file):
                    with open(write_file, "a") as f:
                        f.write(json.dumps(info_dict) + "\n")
                with open(write_file, "a") as f:
                    f.write(json.dumps(res_dict) + "\n")
                print(f"saving to {write_file}")

        else:
            acc_sum = sum(
                sum(log.get("prob").argmax(dim=-1) == log.get("target")) for log in logging_outputs
            )

            prob_list = []
            if len(logging_outputs) == 1:
                prob_list.append(logging_outputs[0].get("prob"))
            else:
                for i in range(len(logging_outputs) - 1):
                    prob_list.append(logging_outputs[i].get("prob"))
            probs = torch.cat(prob_list, dim=0)

            metrics.log_scalar(f"{split}_acc", acc_sum / sample_size, sample_size, round=3)
            metrics.log_scalar(
                "valid_neg_loss", -loss_sum / sample_size / math.log(2), sample_size, round=3
            )
            targets = torch.cat([log.get("target", 0) for log in logging_outputs], dim=0)

            targets = targets[: len(probs)]
            bedroc_list = []
            auc_list = []
            for i in range(len(probs)):
                prob = probs[i]
                target = targets[i]
                label = torch.zeros_like(prob)
                label[target] = 1.0
                cur_auc = roc_auc_score(label.cpu(), prob.cpu())
                auc_list.append(cur_auc)
                bedroc = calculate_bedroc(label.cpu(), prob.cpu(), 80.5)
                bedroc_list.append(bedroc)
            bedroc = np.mean(bedroc_list)
            auc = np.mean(auc_list)

            top_k_acc = top_k_accuracy_score(targets.cpu(), probs.cpu(), k=3, normalize=True)
            metrics.log_scalar(f"{split}_auc", auc, sample_size, round=3)
            metrics.log_scalar(f"{split}_bedroc", bedroc, sample_size, round=3)
            metrics.log_scalar(f"{split}_top3_acc", top_k_acc, sample_size, round=3)

    @staticmethod
    def logging_outputs_can_be_summed(is_train):
        return is_train
