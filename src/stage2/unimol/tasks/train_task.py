"""Stage 2 training from the selected Stage 1 checkpoint.

The paper configuration in configs/stage2.json freezes the pocket MLP and
CSPA. It tunes the ligand adapters and the pocket and sequence LayerNorms.
The registered optimizer preserves the learning rate of each branch.
"""

# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import json
import logging
import os
import random
from datetime import datetime
from xmlrpc.client import Boolean
import numpy as np
import torch
import pickle
from typing import Dict, List, Set, Tuple, Union
from tqdm import tqdm
from unicore import checkpoint_utils
import unicore
from unicore.data import (
    AppendTokenDataset,
    Dictionary,
    EpochShuffleDataset,
    FromNumpyDataset,
    NestedDictionaryDataset,
    PrependTokenDataset,
    RawArrayDataset,
    LMDBDataset,
    RawLabelDataset,
    RightPadDataset,
    RightPadDataset2D,
    TokenizeDataset,
    SortDataset,
    data_utils,
)
from unicore.tasks import UnicoreTask, register_task
from unicore.optim import register_optimizer
from unicore.optim.adam import UnicoreAdam
import unicore.optim.fp16_optimizer as fp16_optimizer
from unimol.data import (
    MultiPocketPairDataset,
    PairDataset,
    AffinityDataset,
    CroppingPocketDataset,
    CroppingDataset,
    CrossDistanceDataset,
    DistanceDataset,
    EdgeTypeDataset,
    KeyDataset,
    LengthDataset,
    NormalizeDataset,
    NormalizeDockingPoseDataset,
    PrependAndAppend2DDataset,
    RemoveHydrogenDataset,
    RemoveHydrogenPocketDataset,
    RightPadDatasetCoord,
    RightPadDatasetCross2D,
    TTADockingPoseDataset,
    AffinityTestDataset,
    AffinityValidDataset,
    AffinityMolDataset,
    AffinityPocketDataset,
    ResamplingDataset,
)
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Scoring.Scoring import CalcBEDROC, CalcAUC, CalcEnrichment
from sklearn.metrics import roc_curve

logger = logging.getLogger(__name__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


_original_fp16_separate_decay_params = fp16_optimizer.separate_decay_params


def _separate_ligand_peft_params(args, params):
    if getattr(args, "optimizer", None) != "peft_adam":
        return _original_fp16_separate_decay_params(args, params)
    base_lr = args.lr[0] if isinstance(args.lr, (list, tuple)) else args.lr
    if bool(getattr(args, "p3_multibranch_peft", False)) or bool(
        getattr(args, "p3_stage1_joint_peft", False)
    ):
        learning_rates = {
            "ligand": getattr(args, "p3_ligand_lr", None) or base_lr,
            "pocket": getattr(args, "p3_pocket_lr", None) or base_lr,
            "sequence": getattr(args, "p3_sequence_lr", None) or base_lr,
            "aggregation": getattr(args, "p3_aggregation_lr", None) or base_lr,
        }
        buckets = {}
        for name, parameter in params:
            if not parameter.requires_grad:
                continue
            if name.startswith(("mol_model.", "mol_project.")):
                scope = "ligand"
            elif name.startswith(("pocket_model.", "pocket_project.")):
                scope = "pocket"
            elif name.startswith(("protein_model.", "protein_project.", "protein_adapters.")):
                scope = "sequence"
            elif name.startswith(("pocket_set_mlp.", "pocket_attention_", "cs_ippp.")):
                scope = "aggregation"
            else:
                raise RuntimeError("unexpected trainable parameter in P3 multibranch PEFT: " + name)
            decay = "no_decay" if name.endswith(".bias") or parameter.ndim == 1 else "decay"
            lr = learning_rates[scope]
            buckets.setdefault((scope, decay, lr), []).append(parameter)
        groups = [
            {
                "params": parameters,
                "weight_decay": 0.0 if decay == "no_decay" else args.weight_decay,
                "lr_scale": lr / base_lr,
                "peft_scope": scope,
                "peft_decay": decay,
            }
            for (scope, decay, lr), parameters in buckets.items()
        ]
        for group in groups:
            print(
                "PEFT_OPTIMIZER_GROUP scope={} decay={} lr_scale={:.12g}".format(
                    group["peft_scope"], group["peft_decay"], group["lr_scale"]
                )
            )
        return groups
    if bool(getattr(args, "p3_joint_pocket_sequence_peft", False)):
        learning_rates = {
            "pocket": getattr(args, "p3_pocket_lr", None) or base_lr,
            "sequence_layernorm": getattr(args, "p3_sequence_ln_lr", None) or base_lr,
            "aggregation": getattr(args, "p3_aggregation_lr", None) or base_lr,
            "fusion": getattr(args, "p3_fusion_lr", None) or base_lr,
        }
        buckets = {}
        for name, parameter in params:
            if not parameter.requires_grad:
                continue
            if name.startswith(("pocket_model.", "pocket_project.")):
                scope = "pocket"
            elif name.startswith("protein_model.esm."):
                scope = "sequence_layernorm"
            elif name.startswith(("pocket_set_mlp.", "pocket_attention_", "cs_ippp.")):
                scope = "aggregation"
            elif name.startswith("p3_fusion_log_"):
                scope = "fusion"
            else:
                raise RuntimeError("unexpected trainable parameter in P3 joint PEFT: " + name)
            decay = "no_decay" if name.endswith(".bias") or parameter.ndim == 1 else "decay"
            lr = learning_rates[scope]
            buckets.setdefault((scope, decay, lr), []).append(parameter)
        return [
            {
                "params": parameters,
                "weight_decay": 0.0 if decay == "no_decay" else args.weight_decay,
                "lr_scale": lr / base_lr,
                "peft_scope": scope,
                "peft_decay": decay,
            }
            for (scope, decay, lr), parameters in buckets.items()
        ]
    pocket_active = getattr(args, "pocket_peft_method", "none") != "none"
    protein_active = getattr(args, "protein_peft_method", "none") != "none"
    new_lr = (
        getattr(args, "protein_peft_new_lr", None)
        if protein_active
        else (
            getattr(args, "pocket_peft_new_lr", None)
            if pocket_active
            else getattr(args, "ligand_peft_new_lr", None)
        )
    ) or base_lr
    head_marker = (
        "protein_project."
        if protein_active
        else ("pocket_project." if pocket_active else "mol_project.")
    )
    buckets = {
        ("head", "decay"): [],
        ("head", "no_decay"): [],
        ("extra", "decay"): [],
        ("extra", "no_decay"): [],
    }
    for name, parameter in params:
        if not parameter.requires_grad:
            continue
        scope = "head" if head_marker in name else "extra"
        decay = "no_decay" if name.endswith(".bias") or parameter.ndim == 1 else "decay"
        buckets[(scope, decay)].append(parameter)
    groups = []
    for (scope, decay), parameters in buckets.items():
        if not parameters:
            continue
        groups.append(
            {
                "params": parameters,
                "weight_decay": 0.0 if decay == "no_decay" else args.weight_decay,
                "lr_scale": 1.0 if scope == "head" else new_lr / base_lr,
                "peft_scope": scope,
                "peft_decay": decay,
            }
        )
    return groups


fp16_optimizer.separate_decay_params = _separate_ligand_peft_params


@register_optimizer("peft_adam")
class LigandPeftAdam(UnicoreAdam):
    def set_lr(self, lr):
        for parameter_group in self.param_groups:
            parameter_group["lr"] = lr * parameter_group.get("lr_scale", 1.0)


def make_mol(s: str, keep_h: bool, add_h: bool, keep_atom_map: bool):
    """
    Builds an RDKit molecule from a SMILES string.

    :param s: SMILES string.
    :param keep_h: Boolean whether to keep hydrogens in the input smiles. This does not add hydrogens, it only keeps them if they are specified.
    :param add_h: Boolean whether to add hydrogens to the input smiles.
    :param keep_atom_map: Boolean whether to keep the original atom mapping.
    :return: RDKit molecule.
    """
    params = Chem.SmilesParserParams()
    params.removeHs = not keep_h if not keep_atom_map else False
    mol = Chem.MolFromSmiles(s, params)

    if add_h:
        mol = Chem.AddHs(mol)

    if keep_atom_map:
        atom_map_numbers = tuple(atom.GetAtomMapNum() for atom in mol.GetAtoms())
        for idx, map_num in enumerate(atom_map_numbers):
            if idx + 1 != map_num:
                new_order = np.argsort(atom_map_numbers).tolist()
                return Chem.rdmolops.RenumberAtoms(mol, new_order)

    return mol


def generate_scaffold(
    mol: Union[str, Chem.Mol, Tuple[Chem.Mol, Chem.Mol]], include_chirality: bool = False
) -> str:
    """
    Computes the Bemis-Murcko scaffold for a SMILES string.
    :param mol: A SMILES or an RDKit molecule.
    :param include_chirality: Whether to include chirality in the computed scaffold..
    :return: The Bemis-Murcko scaffold for the molecule.
    """
    if isinstance(mol, str):
        mol = make_mol(mol, keep_h=False, add_h=False, keep_atom_map=False)
    if isinstance(mol, tuple):
        mol = mol[0]
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)

    return scaffold


def scaffold_split(smi_list, num_sup, seed=1):
    scaffold_dict = {}
    for i, smi in enumerate(smi_list):
        scaffold = generate_scaffold(smi)
        if scaffold not in scaffold_dict:
            scaffold_dict[scaffold] = []
        scaffold_dict[scaffold].append(i)
    scaffold_id_list = [(k, v) for k, v in scaffold_dict.items()]
    random.seed(seed)
    random.shuffle(scaffold_id_list)
    # scaffold_id_list = sorted(scaffold_id_list, key=lambda x: len(x[1]))
    idx_list_all = []
    for scaffold, idx_list in scaffold_id_list:
        idx_list_all += idx_list

    return idx_list_all


def is_older(_version):
    if isinstance(_version, int):
        return _version <= 25
    else:
        dt1 = datetime.strptime("2019-03-01 00:00:00", "%Y-%m-%d %H:%M:%S")
        dt2 = datetime.strptime(_version, "%Y-%m-%d %H:%M:%S")
        return dt2 < dt1


def read_cluster_file(cluster_file):
    protein_clstr_dict = {}
    with open(cluster_file) as f:
        line_in_clstr = []
        for line in f.readlines():
            if line.startswith(">"):
                for a in line_in_clstr:
                    for b in line_in_clstr:
                        if a not in protein_clstr_dict.keys():
                            protein_clstr_dict[a] = []
                        protein_clstr_dict[a].append(b)

                line_in_clstr = []
            else:
                line_in_clstr.append(line.split("|")[1])
    return protein_clstr_dict


@register_task("train_task")
class pocketscreen(UnicoreTask):
    """Task for training transformer auto-encoder models."""

    @staticmethod
    def add_args(parser):
        """Add task-specific arguments to the parser."""
        parser.add_argument(
            "data",
            help="downstream data path",
        )
        parser.add_argument(
            "--finetune-mol-model",
            default=None,
            type=str,
            help="pretrained molecular model path",
        )
        parser.add_argument(
            "--finetune-pocket-model",
            default=None,
            type=str,
            help="pretrained pocket model path",
        )
        parser.add_argument(
            "--restore-model",
            default=None,
            type=str,
            help="pretrained pocket model path",
        )
        parser.add_argument(
            "--dist-threshold",
            type=float,
            default=6.0,
            help="threshold for the distance between the molecule and the pocket",
        )
        parser.add_argument(
            "--max-pocket-atoms",
            type=int,
            default=256,
            help="selected maximum number of atoms in a pocket",
        )
        parser.add_argument(
            "--test-model",
            default=False,
            type=Boolean,
            help="whether test model",
        )
        parser.add_argument("--reg", action="store_true", help="regression task")
        parser.add_argument(
            "--few-shot",
            default=False,
            type=Boolean,
            help="whether few-shot testing",
        )
        parser.add_argument("--sup-num", default=16, type=float)
        parser.add_argument("--valid-set", default="CASF", type=str)
        parser.add_argument("--site-aware-label-train", default=None, type=str)
        parser.add_argument("--site-aware-label-valid", default=None, type=str)
        parser.add_argument(
            "--sampler-type",
            choices=["legacy", "protein_aware", "source_balanced", "target_balanced"],
            default="legacy",
        )
        parser.add_argument("--sampler-config", default=None, type=str)
        parser.add_argument("--pocket-only-finetune", action="store_true")
        parser.add_argument("--protein-only-finetune", action="store_true")
        parser.add_argument("--p3-multi-pocket", action="store_true")
        parser.add_argument("--p3-candidate-pocket-lmdb", default=None, type=str)
        parser.add_argument("--p3-casf-candidate-pocket-lmdb", default=None, type=str)
        parser.add_argument("--p3-max-pockets", default=10, type=int)
        parser.add_argument("--p3-aggregation-only-finetune", action="store_true")
        parser.add_argument("--p3-aggregation-parent-checkpoint", default=None, type=str)
        parser.add_argument("--p3-aggregation-audit-path", default=None, type=str)
        parser.add_argument("--p3-joint-pocket-sequence-peft", action="store_true")
        parser.add_argument("--p3-joint-parent-checkpoint", default=None, type=str)
        parser.add_argument("--p3-joint-audit-path", default=None, type=str)
        parser.add_argument("--p3-multibranch-peft", action="store_true")
        parser.add_argument("--p3-stage1-joint-peft", action="store_true")
        parser.add_argument("--p3-multibranch-parent-checkpoint", default=None, type=str)
        parser.add_argument("--p3-multibranch-train-branches", default=None, type=str)
        parser.add_argument("--p3-multibranch-audit-path", default=None, type=str)
        parser.add_argument("--p3-ligand-lr", default=None, type=float)
        parser.add_argument("--p3-pocket-lr", default=None, type=float)
        parser.add_argument("--p3-sequence-lr", default=None, type=float)
        parser.add_argument("--p3-sequence-ln-lr", default=1e-5, type=float)
        parser.add_argument("--p3-aggregation-lr", default=1e-4, type=float)
        parser.add_argument("--p3-fusion-lr", default=1e-4, type=float)
        parser.add_argument("--casf-valid-data", default=None, type=str)
        parser.add_argument("--allosteric-one-to-many-valid", action="store_true")
        parser.add_argument("--alpha-poc", type=float, default=1.0)
        parser.add_argument("--alpha-prot", type=float, default=1.0)
        # Weights for the pocket and sequence branches of the contrastive objective.
        # The sequence-only baseline bypasses the pocket branch.
        parser.add_argument("--ligand-peft-parent-checkpoint", default=None, type=str)
        parser.add_argument("--ligand-peft-seed", default=None, type=int)
        parser.add_argument("--ligand-peft-new-lr", default=None, type=float)
        parser.add_argument("--ligand-peft-audit-path", default=None, type=str)
        parser.add_argument("--pocket-peft-parent-checkpoint", default=None, type=str)
        parser.add_argument("--pocket-peft-seed", default=None, type=int)
        parser.add_argument("--pocket-peft-new-lr", default=None, type=float)
        parser.add_argument("--pocket-peft-audit-path", default=None, type=str)
        # Protein PEFT args (P2: ESM-2 protein encoder fine-tuning)
        parser.add_argument("--protein-peft-parent-checkpoint", default=None, type=str)
        parser.add_argument("--protein-peft-seed", default=None, type=int)
        parser.add_argument("--protein-peft-new-lr", default=None, type=float)
        parser.add_argument("--protein-peft-audit-path", default=None, type=str)
        parser.add_argument("--max-lignum", type=int, default=16)
        parser.add_argument("--test-max-lignum", type=int, default=512)
        parser.add_argument(
            "--split-method",
            type=str,
            default="random",
            help="split method for few-shot testing",
        )
        parser.add_argument(
            "--results-path",
            type=str,
            default=None,
            help="results path for few-shot testing",
        )
        parser.add_argument("--assay-idx", type=int, default=0)
        parser.add_argument("--contras-weight", type=float, default=0.5)
        parser.add_argument(
            "--mol-weight",
            type=float,
            default=1.0,
            help="weight of corrected target-to-ligand loss inside the contrastive objective",
        )
        parser.add_argument("--rank-weight", type=float, default=0.5)
        parser.add_argument(
            "--p3-early-enrichment-loss",
            action="store_true",
            help="train the P3 pocket head with target-balanced hard-negative retrieval loss",
        )
        parser.add_argument(
            "--p3-hard-negative-k",
            type=int,
            default=8,
        )
        parser.add_argument(
            "--p3-hard-negative-margin",
            type=float,
            default=0.0,
        )
        parser.add_argument(
            "--p3-weak-anchor-weight",
            type=float,
            default=0.25,
        )
        parser.add_argument(
            "--lambda-het",
            type=float,
            default=0.10,
            help="weight for the legacy activity-threshold heterogeneity regularizer",
        )
        parser.add_argument("--protein-similarity-thres", type=float, default=1.0)
        parser.add_argument("--neg-margin", type=float, default=2.0)
        parser.add_argument("--demo-lig-file", type=str, default="")
        parser.add_argument("--demo-prot-file", type=str, default="")
        parser.add_argument("--demo-split-file", type=str, default="")
        parser.add_argument("--case-train-ligfile", type=str, default="")
        parser.add_argument("--case-test-ligfile", type=str, default="")
        parser.add_argument("--active-learning-resfile", type=str, default="")

    def build_optimizer(self, args, model):
        from torch.optim import AdamW

        peft_method = getattr(args, "ligand_peft_method", "none")
        if peft_method != "none":
            head_decay, head_no_decay = [], []
            extra_decay, extra_no_decay = [], []
            for name, parameter in model.named_parameters():
                if not parameter.requires_grad:
                    continue
                is_head = name.startswith("mol_project.")
                no_decay = parameter.ndim == 1 or name.endswith(".bias")
                if is_head and no_decay:
                    head_no_decay.append(parameter)
                elif is_head:
                    head_decay.append(parameter)
                elif no_decay:
                    extra_no_decay.append(parameter)
                else:
                    extra_decay.append(parameter)
            new_lr = args.ligand_peft_new_lr or args.lr
            groups = []
            for params, lr, weight_decay in (
                (head_decay, args.lr, args.weight_decay),
                (head_no_decay, args.lr, 0.0),
                (extra_decay, new_lr, args.weight_decay),
                (extra_no_decay, new_lr, 0.0),
            ):
                if params:
                    groups.append({"params": params, "lr": lr, "weight_decay": weight_decay})
            return AdamW(groups, betas=(0.9, 0.999), eps=args.adam_eps)

        base_lr = args.lr
        curv_lr = base_lr * 10
        curv_params = [
            p for n, p in model.named_parameters() if n.endswith("curv") and p.requires_grad
        ]
        other_params = [
            p for n, p in model.named_parameters() if p.requires_grad and not n.endswith("curv")
        ]
        return AdamW(
            [
                {"params": other_params},
                {"params": curv_params, "lr": curv_lr, "weight_decay": 0.0},
            ],
            lr=base_lr,
            betas=(0.9, 0.999),
            weight_decay=args.weight_decay,
        )

    def __init__(self, args, dictionary, pocket_dictionary):
        super().__init__(args)
        self.dictionary = dictionary
        self.pocket_dictionary = pocket_dictionary
        self.seed = args.seed
        # add mask token
        self.mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
        self.pocket_mask_idx = pocket_dictionary.add_symbol("[MASK]", is_special=True)
        self.mol_reps = None
        self.keys = None

    def reduce_metrics(self, logging_outputs, loss, split="train"):
        """Aggregate logging outputs from data parallel training."""
        from unicore import metrics, utils

        bsz = sum(log.get("bsz", 0) for log in logging_outputs)
        metrics.log_scalar("bsz", bsz, priority=190, round=1)

        loss.__class__.reduce_metrics(logging_outputs, split, self.args)

    @classmethod
    def setup_task(cls, args, **kwargs):
        mol_dictionary = Dictionary.load(os.path.join(PROJECT_ROOT, "vocab", "dict_mol.txt"))
        pocket_dictionary = Dictionary.load(os.path.join(PROJECT_ROOT, "vocab", "dict_pkt.txt"))
        logger.info("ligand dictionary: {} types".format(len(mol_dictionary)))
        logger.info("pocket dictionary: {} types".format(len(pocket_dictionary)))
        return cls(args, mol_dictionary, pocket_dictionary)

    def load_few_shot_demo_dataset(self, split, **kwargs):
        ligands_lmdb = os.path.join(self.args.demo_lig_file)
        pocket_lmdb = os.path.join(self.args.demo_prot_file)
        split_info = json.load(open(self.args.demo_split_file))
        import copy

        pair_label = copy.deepcopy(split_info)

        if split == "train":
            pair_label["ligands"] = [lig for lig in split_info["train"]]
        else:
            pair_label["ligands"] = [lig for lig in split_info["test"]]
        pair_label["ligands"] = sorted(pair_label["ligands"], key=lambda x: x["act"], reverse=True)

        pocket_dataset = self.load_pockets_dataset(pocket_lmdb, is_train=split == "train")
        mol_dataset = self.load_mols_dataset(
            ligands_lmdb, "atoms", "coordinates", is_train=split == "train"
        )
        dataset = PairDataset(
            self.args, pocket_dataset, mol_dataset, [pair_label], split, use_cache=False
        )

        self.datasets[split] = dataset
        return dataset

    def load_few_shot_TYK2_FEP_dataset(self, split, **kwargs):
        save_path = f"{self.args.data}/FEP"
        ligands_lmdb = os.path.join(f"{self.args.data}/case_study/tyk2_fep_ligands.lmdb")
        pocket_lmdb = os.path.join(f"{self.args.data}/FEP/proteins.lmdb")
        pair_label_all = json.load(open(f"{self.args.data}/case_study/tyk2_fep.json"))
        pair_label_all = [pair_label_all]
        import pandas as pd

        train_smiles = set(pd.read_csv(self.args.case_train_ligfile)["Smiles"].tolist())
        test_smiles = set(pd.read_csv(self.args.case_test_ligfile)["Smiles"].tolist())

        act_all = []
        avgact_train = 6.955628350893639
        for pair_label in pair_label_all:
            pair_label["assay_id"] = "tyk2"
            act_all += [x["act"] for x in pair_label["ligands"]]
            if split == "train":
                pair_label["ligands"] = [
                    lig for lig in pair_label["ligands"] if lig["smi"] in train_smiles
                ]
            else:
                pair_label["ligands"] = [
                    lig for lig in pair_label["ligands"] if lig["smi"] in test_smiles
                ]
            pair_label["ligands"] = sorted(
                pair_label["ligands"], key=lambda x: x["act"], reverse=True
            )

        print("average activity of tyk2:", np.mean(act_all))
        print("moving the average to be", avgact_train)
        for assay in pair_label_all:
            for lig in assay["ligands"]:
                lig["act"] = (lig["act"] - np.mean(act_all)) / np.std(act_all) + avgact_train

        pocket_dataset = self.load_pockets_dataset(pocket_lmdb, is_train=split == "train")
        mol_dataset = self.load_mols_dataset(
            ligands_lmdb, "atoms", "coordinates", is_train=split == "train"
        )
        dataset = PairDataset(
            self.args, pocket_dataset, mol_dataset, pair_label_all, split, use_cache=False
        )

        self.datasets[split] = dataset
        return dataset

    def load_few_shot_FEP_dataset(self, split, **kwargs):
        data_path = f"{self.args.data}/FEP"
        ligands_lmdb = os.path.join(f"{data_path}/ligands.lmdb")
        pocket_lmdb = os.path.join(f"{data_path}/proteins.lmdb")
        pair_label_all = json.load(open(f"{data_path}/fep_labels.json"))

        for pair_label in pair_label_all:
            pair_label["assay_id"] = pair_label["uniprot"]
            if self.args.sup_num < 1:
                k_shot = int(self.args.sup_num * len(pair_label["ligands"]))
            else:
                k_shot = int(self.args.sup_num)
            random.seed(self.args.seed)
            random.shuffle(pair_label["ligands"])
            if split == "train":
                pair_label["ligands"] = sorted(
                    pair_label["ligands"][:k_shot], key=lambda x: x["act"], reverse=True
                )
            else:
                pair_label["ligands"] = sorted(
                    pair_label["ligands"][k_shot:], key=lambda x: x["act"], reverse=True
                )

        pocket_dataset = self.load_pockets_dataset(pocket_lmdb, is_train=split == "train")
        mol_dataset = self.load_mols_dataset(
            ligands_lmdb, "atoms", "coordinates", is_train=split == "train"
        )
        dataset = PairDataset(
            self.args, pocket_dataset, mol_dataset, pair_label_all, split, use_cache=False
        )

        self.datasets[split] = dataset
        return dataset

    def load_few_shot_ood_dataset(self, split, **kwargs):
        data_path = f"{self.args.data}/OOD"
        mol_data_path = os.path.join(data_path, "oodtest_unit=%_lig.lmdb")
        pocket_data_path = os.path.join(data_path, "oodtest_unit=%_prot.lmdb")
        assay_test_ood = json.load(open(os.path.join(data_path, "oodtest_unit=%.json")))
        act_all = []
        avgact_train = 6.955628350893639
        for assay in assay_test_ood:
            if self.args.sup_num < 1:
                k_shot = int(self.args.sup_num * len(assay["ligands"]))
            else:
                k_shot = int(self.args.sup_num)

            if self.args.split_method == "random":
                select_index = list(range(len(assay["ligands"])))
                random.seed(self.args.seed)
                random.shuffle(select_index)
            elif self.args.split_method == "scaffold":
                smi_list = [x["smi"] for x in assay["ligands"]]
                select_index = scaffold_split(smi_list, k_shot)
            else:
                raise ValueError(
                    f"Invalid split method: {self.args.split_method}. Supported methods are 'random' and 'scaffold'"
                )

            if split == "train":
                assay["ligands"] = [assay["ligands"][idx] for idx in select_index[:k_shot]]
            else:
                assay["ligands"] = [assay["ligands"][idx] for idx in select_index[k_shot:]]
            assay["ligands"] = [{"smi": x["smi"], "act": -x["act"]} for x in assay["ligands"]]
            assay["ligands"] = sorted(assay["ligands"], key=lambda x: x["act"], reverse=True)
            act_all += [x["act"] for x in assay["ligands"]]

        print("average activity of ood:", np.mean(act_all))
        print("moving the average to be", avgact_train)
        for assay in assay_test_ood:
            for lig in assay["ligands"]:
                lig["act"] = lig["act"] - np.mean(act_all) + avgact_train

        pocket_dataset = self.load_pockets_dataset(pocket_data_path, is_train=split == "train")
        mol_dataset = self.load_mols_dataset(
            mol_data_path, "atoms", "coordinates", is_train=split == "train"
        )
        dataset = PairDataset(
            self.args, pocket_dataset, mol_dataset, assay_test_ood, split, use_cache=False
        )

        self.datasets[split] = dataset
        return dataset

    def load_few_shot_timesplit(self, split, **kwargs):
        mol_data_path = os.path.join(self.args.data, "test_lig_timesplit.lmdb")
        pocket_data_path = os.path.join(self.args.data, "test_prot_timesplit.lmdb")
        test_assays = json.load(open(os.path.join(self.args.data, "assay_test_timesplit.json")))

        for assay in test_assays:
            if self.args.sup_num < 1:
                k_shot = int(self.args.sup_num * len(assay["ligands"]))
            else:
                k_shot = int(self.args.sup_num)

            if self.args.split_method == "random":
                select_index = list(range(len(assay["ligands"])))
                random.seed(self.args.seed)
                random.shuffle(select_index)
            elif self.args.split_method == "scaffold":
                smi_list = [x["smi"] for x in assay["ligands"]]
                select_index = scaffold_split(smi_list, k_shot, self.args.seed)
            else:
                raise ValueError(
                    f"Invalid split method: {self.args.split_method}. Supported methods are 'random' and 'scaffold'"
                )

            if split == "train":
                assay["ligands"] = [assay["ligands"][idx] for idx in select_index[:k_shot]]
            else:
                assay["ligands"] = [assay["ligands"][idx] for idx in select_index[k_shot:]]
            assay["ligands"] = sorted(assay["ligands"], key=lambda x: x["act"], reverse=True)

        pocket_dataset = self.load_pockets_dataset(pocket_data_path, is_train=split == "train")
        mol_dataset = self.load_mols_dataset(
            mol_data_path, "atoms", "coordinates", is_train=split == "train"
        )
        dataset = PairDataset(
            self.args, pocket_dataset, mol_dataset, assay_test_unseen, split, use_cache=True
        )

        self.datasets[split] = dataset
        return dataset

    def load_dataset(self, split, **kwargs):
        """Load a given dataset split.
        'smi','pocket','atoms','coordinates','pocket_atoms','pocket_coordinates'
        Args:
            split (str): name of the data scoure (e.g., bppp)
        """
        if self.args.few_shot:
            if self.args.valid_set == "TYK2":
                return self.load_few_shot_TYK2_FEP_dataset(split, **kwargs)
            elif self.args.valid_set == "FEP":
                return self.load_few_shot_FEP_dataset(split, **kwargs)
            elif self.args.valid_set == "TIME":
                return self.load_few_shot_timesplit(split, **kwargs)
            elif self.args.valid_set == "OOD":
                return self.load_few_shot_ood_dataset(split, **kwargs)
            elif self.args.valid_set == "DEMO":
                return self.load_few_shot_demo_dataset(split, **kwargs)

        if self.args.site_aware_label_train and (
            split == "train"
            or split == "asd_valid"
            or (split == "valid" and getattr(self.args, "allosteric_one_to_many_valid", False))
        ):
            label_path = (
                self.args.site_aware_label_train
                if split == "train"
                else self.args.site_aware_label_valid
            )
            if not label_path:
                raise ValueError("--site-aware-label-valid is required")
            mol_dataset = self.load_mols_dataset(
                os.path.join(self.args.data, "ligands.lmdb"),
                "atoms",
                "coordinates",
                is_train=split == "train",
            )
            with open(label_path) as handle:
                pair_label = json.load(handle)
            if self.args.p3_multi_pocket:
                if not self.args.p3_candidate_pocket_lmdb:
                    raise ValueError("--p3-candidate-pocket-lmdb is required")
                if self.args.p3_max_pockets <= 0:
                    raise ValueError("--p3-max-pockets must be positive")
                raw_candidates = LMDBDataset(self.args.p3_candidate_pocket_lmdb)
                ranked_candidates = {}
                forbidden_truth_fields = {
                    "site_type",
                    "truth_overlap",
                    "truth_site",
                    "oracle_label",
                    "is_allosteric",
                }
                observed_truth_fields = set()
                truth_flag_violations = []
                for item in raw_candidates:
                    observed_truth_fields.update(forbidden_truth_fields & set(item))
                    if item.get("contains_truth_annotation", False):
                        truth_flag_violations.append(item.get("candidate_pocket_key"))
                    uniprot = str(item["uniprot"])
                    key = str(item.get("candidate_pocket_key") or item["pocket"])
                    rank = int(item["fpocket_rank"])
                    ranked_candidates.setdefault(uniprot, []).append((rank, key))
                if observed_truth_fields or truth_flag_violations:
                    raise ValueError(
                        "P3 candidate LMDB leaks offline truth: fields={} flags={}".format(
                            sorted(observed_truth_fields),
                            truth_flag_violations[:10],
                        )
                    )
                candidate_keys_by_uniprot = {
                    uniprot: [
                        key
                        for _, key in sorted(items, key=lambda value: (value[0], value[1]))[
                            : self.args.p3_max_pockets
                        ]
                    ]
                    for uniprot, items in ranked_candidates.items()
                }
                pocket_dataset = self.load_pockets_dataset(
                    self.args.p3_candidate_pocket_lmdb,
                    is_train=split == "train",
                )
                pair_dataset = MultiPocketPairDataset(
                    self.args,
                    pocket_dataset,
                    mol_dataset,
                    pair_label,
                    split=split,
                    candidate_keys_by_uniprot=candidate_keys_by_uniprot,
                    use_cache=False,
                    evaluation_kind=(
                        None
                        if split == "train"
                        else (
                            "allosteric_one_to_many"
                            if self.args.allosteric_one_to_many_valid
                            else "asd"
                        )
                    ),
                )
                selected_targets = {str(item["uniprot"]) for item in pair_label}
                self.p3_candidate_audit = {
                    "candidate_lmdb": self.args.p3_candidate_pocket_lmdb,
                    "selected_pocket_count": sum(
                        len(candidate_keys_by_uniprot[target]) for target in selected_targets
                    ),
                    "max_pockets": self.args.p3_max_pockets,
                    "truth_fields_present": sorted(observed_truth_fields),
                    "truth_flag_violation_count": len(truth_flag_violations),
                }
            else:
                pocket_dataset = self.load_pockets_dataset(
                    os.path.join(self.args.data, "train_prot_all_blend.lmdb"),
                    is_train=split == "train",
                )
                pair_dataset = PairDataset(
                    self.args,
                    pocket_dataset,
                    mol_dataset,
                    pair_label,
                    split="train" if split == "train" else "valid",
                    use_cache=False,
                    evaluation_kind=(
                        None
                        if split == "train"
                        else (
                            "allosteric_one_to_many"
                            if self.args.allosteric_one_to_many_valid
                            else "asd"
                        )
                    ),
                )
            if split == "train":
                with data_utils.numpy_seed(self.args.seed):
                    shuffle = np.random.permutation(len(pair_dataset))
                self.datasets[split] = ResamplingDataset(
                    SortDataset(pair_dataset, sort_order=[shuffle])
                )
            else:
                self.datasets[split] = pair_dataset
            logger.info(
                "loaded ASD site-aware %s split with %d assays; PDBBind disabled",
                split,
                len(pair_label),
            )
            return self.datasets[split]

        protein_clstr_dict = {}
        if self.args.protein_similarity_thres == 0.4:
            protein_clstr_dict_40 = read_cluster_file(f"{self.args.data}/uniport40.clstr")
            protein_clstr_dict = protein_clstr_dict_40
        elif self.args.protein_similarity_thres == 0.8:
            protein_clstr_dict_80 = read_cluster_file(f"{self.args.data}/uniport80.clstr")
            protein_clstr_dict = protein_clstr_dict_80

        if split == "train" or (split == "valid" and self.args.valid_set == "TIME"):
            mol_data_path = os.path.join(self.args.data, "ligands.lmdb")
            pocket_data_path = os.path.join(self.args.data, "train_prot_all_blend.lmdb")
            mol_dataset = self.load_mols_dataset(
                mol_data_path, "atoms", "coordinates", is_train=split == "train"
            )
            pocket_dataset = self.load_pockets_dataset(pocket_data_path, is_train=split == "train")
            pair_label_1 = json.load(
                open(os.path.join(self.args.data, "train_label_pdbbind_seq.json"))
            )
            pair_label_2 = json.load(open(os.path.join(self.args.data, "labels.json")))
            test_datasets_root = os.path.join(PROJECT_ROOT, "test_datasets")
            if self.args.valid_set == "TIME":
                pair_label_2_new = []
                for assay in pair_label_2:
                    version = assay["version"]
                    version_older = is_older(version)
                    if version_older and split == "train":
                        pair_label_2_new.append(assay)
                    elif (not version_older) and split == "valid":
                        lig_new = [lig for lig in assay["ligands"] if lig["rel"] == "="]
                        assay["ligands"] = lig_new
                        if len(assay["ligands"]) >= 10:
                            pair_label_2_new.append(assay)
                pair_label_2 = pair_label_2_new
            else:
                repeat_ligands = json.load(
                    open(os.path.join(self.args.data, "fep_repeat_ligands_can.json"))
                )
                if "no_similar_ligand" in self.args.save_dir:
                    sim_ligands_cache = os.path.join(self.args.data, "fep_similar_ligands_0d5.json")
                    repeat_ligands += json.load(open(sim_ligands_cache))

                pair_label_2_new = []
                repeat_ligands = set(repeat_ligands)
                for assay in pair_label_2:
                    ligands_new = []
                    for lig in assay["ligands"]:
                        if lig["smi"] not in repeat_ligands:
                            ligands_new.append(lig)
                    if len(ligands_new) >= 3:
                        assay["ligands"] = ligands_new
                        pair_label_2_new.append(assay)
                pair_label_2 = pair_label_2_new

                non_repeat_assayids = json.load(
                    open(os.path.join(self.args.data, "fep_assays.json"))
                )
                non_repeat_assayids = set(non_repeat_assayids)

                pair_label_2 = [
                    x for x in pair_label_2 if (x["assay_id"] not in non_repeat_assayids)
                ]

                testset_uniport_root = f"{self.args.data}"
                if self.args.valid_set == "CASF":
                    # remove all testset protein by default
                    testset_uniprot_lst = []
                    testset_uniprot_lst += [
                        x[0] for x in json.load(open(f"{test_datasets_root}/dude.json"))
                    ]
                    testset_uniprot_lst += [
                        x[0] for x in json.load(open(f"{test_datasets_root}/PCBA.json"))
                    ]
                    testset_uniprot_lst += [
                        x[0] for x in json.load(open(f"{test_datasets_root}/dekois.json"))
                    ]

                    # remove all similar protein
                    if "no_similar_protein" in self.args.save_dir:
                        testset_uniprot_lst_new = []
                        for uniprot in testset_uniprot_lst:
                            testset_uniprot_lst_new += protein_clstr_dict.get(uniprot, [uniprot])
                            testset_uniprot_lst_new.append(uniprot)
                        testset_uniprot_lst = testset_uniprot_lst_new
                    print(testset_uniprot_lst)
                elif self.args.valid_set == "FEP":
                    # don't remove similar protein by default (lead optimization sceneario)
                    testset_uniprot_lst = []

                    # remove all similar protein
                    if "no_similar_protein" in self.args.save_dir:
                        testset_uniprot_lst += [
                            x[0] for x in json.load(open(f"{testset_uniport_root}/FEP.json"))
                        ]
                        testset_uniprot_lst_new = []
                        for uniprot in testset_uniprot_lst:
                            testset_uniprot_lst_new += protein_clstr_dict.get(uniprot, [uniprot])
                            testset_uniprot_lst_new.append(uniprot)
                        testset_uniprot_lst = testset_uniprot_lst_new
                        print(testset_uniprot_lst)

                else:
                    testset_uniprot_lst = []

                pair_label_2 = [
                    x for x in pair_label_2 if (x["uniprot"] not in testset_uniprot_lst)
                ]

                if "no_similar_protein" in self.args.save_dir:
                    pair_label_1 = [
                        x for x in pair_label_1 if (x["uniprot"] not in testset_uniprot_lst)
                    ]

            pair_label = pair_label_2
            if split == "train":
                pair_label += pair_label_1
            pair_dataset = PairDataset(
                self.args,
                pocket_dataset,
                mol_dataset,
                pair_label,
                split=split,
                use_cache=True,
                cache_dir=self.args.data,
            )

        elif split == "valid" and self.args.valid_set == "CASF":
            # casf valid
            split_old = split
            split = "valid"
            valid_data = self.args.casf_valid_data or self.args.data
            mol_data_path = os.path.join(valid_data, split + "_lig.lmdb")
            pocket_data_path = os.path.join(valid_data, split + "_prot.lmdb")
            pair_label = json.load(open(os.path.join(valid_data, split + "_label_seq.json")))
            split = split_old
            mol_dataset = self.load_mols_dataset(mol_data_path, "atoms", "coordinates")
            if self.args.p3_multi_pocket:
                candidate_lmdb = self.args.p3_casf_candidate_pocket_lmdb
                if not candidate_lmdb:
                    raise ValueError("--p3-casf-candidate-pocket-lmdb is required")
                raw_candidates = LMDBDataset(candidate_lmdb)
                ranked_candidates = {}
                forbidden_truth_fields = {
                    "site_type",
                    "truth_overlap",
                    "truth_site",
                    "oracle_label",
                    "is_allosteric",
                }
                for item in raw_candidates:
                    present = forbidden_truth_fields & set(item)
                    if present or item.get("contains_truth_annotation", False):
                        raise ValueError(
                            "P3 CASF candidate LMDB leaks truth: {}".format(sorted(present))
                        )
                    uniprot = str(item["uniprot"])
                    key = str(item.get("candidate_pocket_key") or item["pocket"])
                    ranked_candidates.setdefault(uniprot, []).append(
                        (int(item["fpocket_rank"]), key)
                    )
                candidate_keys_by_uniprot = {
                    uniprot: [
                        key
                        for _, key in sorted(items, key=lambda value: (value[0], value[1]))[
                            : self.args.p3_max_pockets
                        ]
                    ]
                    for uniprot, items in ranked_candidates.items()
                }
                pocket_dataset = self.load_pockets_dataset(candidate_lmdb)
                pair_dataset = MultiPocketPairDataset(
                    self.args,
                    pocket_dataset,
                    mol_dataset,
                    pair_label,
                    split,
                    candidate_keys_by_uniprot,
                    use_cache=False,
                    evaluation_kind="casf",
                )
            else:
                pocket_dataset = self.load_pockets_dataset(pocket_data_path)
                pair_dataset = PairDataset(
                    self.args,
                    pocket_dataset,
                    mol_dataset,
                    pair_label,
                    split,
                    use_cache=False,
                    evaluation_kind="casf",
                )
        elif split == "valid" and self.args.valid_set == "FEP":
            # fep valid
            save_path = f"{self.args.data}/FEP"
            mol_data_path = os.path.join(f"{save_path}/ligands.lmdb")
            pocket_data_path = os.path.join(f"{save_path}/proteins.lmdb")
            pair_label = json.load(open(f"{save_path}/fep_labels.json"))
            mol_dataset = self.load_mols_dataset(mol_data_path, "atoms", "coordinates")
            pocket_dataset = self.load_pockets_dataset(pocket_data_path)
            pair_dataset = PairDataset(
                self.args, pocket_dataset, mol_dataset, pair_label, split, use_cache=False
            )

        if split == "train":
            with data_utils.numpy_seed(self.args.seed):
                shuffle = np.random.permutation(len(pair_dataset))

            self.datasets[split] = SortDataset(
                pair_dataset,
                sort_order=[shuffle],
            )
            self.datasets[split] = ResamplingDataset(self.datasets[split])
        else:
            self.datasets[split] = pair_dataset
        return pair_dataset

    def load_mols_dataset(self, data_path, atoms, coords, **kwargs):
        dataset = LMDBDataset(data_path)
        # label_dataset = KeyDataset(dataset, "label")
        dataset = AffinityMolDataset(
            dataset,
            self.args.seed,
            atoms,
            coords,
            is_train=kwargs.get("is_train", False),
        )

        smi_dataset = KeyDataset(dataset, "smi")
        if kwargs.get("load_name", False):
            name_dataset = KeyDataset(dataset, "name")

        def PrependAndAppend(dataset, pre_token, app_token):
            dataset = PrependTokenDataset(dataset, pre_token)
            return AppendTokenDataset(dataset, app_token)

        dataset = RemoveHydrogenDataset(dataset, "atoms", "coordinates", True, True)
        dataset = CroppingDataset(
            dataset,
            self.seed,
            atoms,
            coords,
            self.args.max_pocket_atoms // 4,
        )
        apo_dataset = NormalizeDataset(dataset, "coordinates")

        src_dataset = KeyDataset(apo_dataset, "atoms")
        len_dataset = LengthDataset(src_dataset)
        src_dataset = TokenizeDataset(
            src_dataset, self.dictionary, max_seq_len=self.args.max_seq_len
        )
        coord_dataset = KeyDataset(apo_dataset, "coordinates")
        src_dataset = PrependAndAppend(src_dataset, self.dictionary.bos(), self.dictionary.eos())
        edge_type = EdgeTypeDataset(src_dataset, len(self.dictionary))
        coord_dataset = FromNumpyDataset(coord_dataset)
        distance_dataset = DistanceDataset(coord_dataset)
        coord_dataset = PrependAndAppend(coord_dataset, 0.0, 0.0)
        distance_dataset = PrependAndAppend2DDataset(distance_dataset, 0.0)

        in_datasets = {
            "net_input": {
                "mol_src_tokens": RightPadDataset(
                    src_dataset,
                    pad_idx=self.dictionary.pad(),
                ),
                "mol_src_distance": RightPadDataset2D(
                    distance_dataset,
                    pad_idx=0,
                ),
                "mol_src_edge_type": RightPadDataset2D(
                    edge_type,
                    pad_idx=0,
                ),
            },
            "smi_name": RawArrayDataset(smi_dataset),
            # "target":  RawArrayDataset(label_dataset),
            "mol_len": RawArrayDataset(len_dataset),
        }
        if kwargs.get("load_name", False):
            in_datasets["name"] = name_dataset

        nest_dataset = NestedDictionaryDataset(in_datasets)
        return nest_dataset

    def load_pockets_dataset(self, data_path, **kwargs):

        dataset = LMDBDataset(data_path)

        dataset = AffinityPocketDataset(
            dataset,
            self.args.seed,
            "pocket_atoms",
            "pocket_coordinates",
            is_train=kwargs.get("is_train", False),
            pocket="pocket",
        )
        poc_dataset = KeyDataset(dataset, "pocket")

        def PrependAndAppend(dataset, pre_token, app_token):
            dataset = PrependTokenDataset(dataset, pre_token)
            return AppendTokenDataset(dataset, app_token)

        dataset = RemoveHydrogenPocketDataset(
            dataset,
            "pocket_atoms",
            "pocket_coordinates",
            True,
            True,
        )
        crop_indices = None
        if kwargs.get("is_train", False) and getattr(self.args, "p3_multi_pocket", False):
            index_path = os.path.splitext(data_path)[0] + ".crop_indices.json"
            with open(index_path, encoding="utf-8") as handle:
                crop_indices = json.load(handle)
        dataset = CroppingPocketDataset(
            dataset,
            self.seed,
            "pocket_atoms",
            "pocket_coordinates",
            self.args.max_pocket_atoms,
            crop_indices=crop_indices,
        )

        apo_dataset = NormalizeDataset(dataset, "pocket_coordinates")

        src_pocket_dataset = KeyDataset(apo_dataset, "pocket_atoms")
        len_dataset = LengthDataset(src_pocket_dataset)
        src_pocket_dataset = TokenizeDataset(
            src_pocket_dataset,
            self.pocket_dictionary,
            max_seq_len=self.args.max_seq_len,
        )
        coord_pocket_dataset = KeyDataset(apo_dataset, "pocket_coordinates")
        src_pocket_dataset = PrependAndAppend(
            src_pocket_dataset,
            self.pocket_dictionary.bos(),
            self.pocket_dictionary.eos(),
        )
        pocket_edge_type = EdgeTypeDataset(src_pocket_dataset, len(self.pocket_dictionary))
        coord_pocket_dataset = FromNumpyDataset(coord_pocket_dataset)
        distance_pocket_dataset = DistanceDataset(coord_pocket_dataset)
        coord_pocket_dataset = PrependAndAppend(coord_pocket_dataset, 0.0, 0.0)
        distance_pocket_dataset = PrependAndAppend2DDataset(distance_pocket_dataset, 0.0)

        nest_dataset = NestedDictionaryDataset(
            {
                "net_input": {
                    "pocket_src_tokens": RightPadDataset(
                        src_pocket_dataset,
                        pad_idx=self.pocket_dictionary.pad(),
                    ),
                    "pocket_src_distance": RightPadDataset2D(
                        distance_pocket_dataset,
                        pad_idx=0,
                    ),
                    "pocket_src_edge_type": RightPadDataset2D(
                        pocket_edge_type,
                        pad_idx=0,
                    ),
                    "pocket_src_coord": RightPadDatasetCoord(
                        coord_pocket_dataset,
                        pad_idx=0,
                    ),
                },
                "pocket_name": RawArrayDataset(poc_dataset),
                "pocket_len": RawArrayDataset(len_dataset),
            },
        )
        return nest_dataset

    def build_model(self, args):
        from unicore import models

        model = models.build_model(args, self)
        active_peft = sum(
            method != "none"
            for method in (
                args.ligand_peft_method,
                args.pocket_peft_method,
                args.protein_peft_method,
            )
        )
        cs_ippp_tuning = args.p3_pooling == "cs_ippp" and args.p3_aggregation_only_finetune
        cs_ippp_stage1_joint = args.p3_pooling == "cs_ippp" and args.p3_stage1_joint_peft
        cs_ippp_frozen_head = args.p3_pooling == "cs_ippp" and args.p3_multibranch_peft
        cs_ippp_stage2 = args.p3_pooling == "cs_ippp" and args.p3_joint_pocket_sequence_peft
        ligand_score_aggregation = bool(getattr(args, "p3_ligand_score_aggregation", False))
        if ligand_score_aggregation and not (
            cs_ippp_tuning or cs_ippp_stage1_joint or cs_ippp_frozen_head
        ):
            raise ValueError(
                "Ligand score aggregation requires a compatible Stage 1 or Stage 2 tuning mode"
            )
        if ligand_score_aggregation and getattr(args, "p3_early_enrichment_loss", False):
            raise ValueError("ligand score aggregation currently uses the HCC/ranking objective")
        if args.p3_pooling == "cs_ippp" and not (
            cs_ippp_tuning or cs_ippp_stage1_joint or cs_ippp_frozen_head or cs_ippp_stage2
        ):
            raise ValueError(
                "CS-IPPP training requires Stage 1 aggregation-only, Stage 1 joint PEFT, or Stage 2 joint tuning"
            )
        if cs_ippp_stage2 and not getattr(args, "p3_learnable_fusion", False):
            raise ValueError("CS-IPPP Stage 2 requires --p3-learnable-fusion")
        if getattr(args, "p3_learnable_fusion", False) and not args.p3_joint_pocket_sequence_peft:
            raise ValueError("learnable fusion is restricted to P3 joint tuning")
        if cs_ippp_tuning and any(
            getattr(args, key, None)
            for key in (
                "ligand_peft_parent_checkpoint",
                "pocket_peft_parent_checkpoint",
                "protein_peft_parent_checkpoint",
            )
        ):
            raise ValueError("CS-IPPP uses only --p3-aggregation-parent-checkpoint")
        if cs_ippp_tuning and active_peft:
            raise ValueError(
                "CS-IPPP Stage 1 requires original HypSeek: all PEFT methods must be none"
            )
        active_isolated_modes = (
            1 if cs_ippp_tuning else active_peft + int(args.p3_aggregation_only_finetune)
        )
        if (
            args.p3_joint_pocket_sequence_peft
            or args.p3_multibranch_peft
            or args.p3_stage1_joint_peft
        ):
            active_isolated_modes = 1
        if active_isolated_modes > 1:
            raise ValueError(
                "ligand, pocket, protein PEFT, and P3 aggregation-only tuning are mutually exclusive"
            )
        if args.p3_multi_pocket and (args.pocket_only_finetune or args.protein_only_finetune):
            raise ValueError("P3 must keep the full three-branch training path")
        if args.p3_stage1_joint_peft and args.p3_multibranch_peft:
            raise ValueError("select only one P3 multibranch mode")
        if args.p3_multibranch_peft or args.p3_stage1_joint_peft:
            if not args.p3_multi_pocket or not args.p3_aggregation_mlp:
                raise ValueError(
                    "P3 multibranch PEFT requires multi-pocket mode and the residual MLP"
                )
            if args.p3_aggregation_bottleneck != 512:
                raise ValueError("P3 multibranch PEFT fixes the aggregation bottleneck at 512")
            if args.p3_multibranch_parent_checkpoint is None:
                raise ValueError("--p3-multibranch-parent-checkpoint is required")
            if not args.p3_multibranch_train_branches:
                raise ValueError("--p3-multibranch-train-branches is required")
            train_branches = {
                value.strip()
                for value in args.p3_multibranch_train_branches.split(",")
                if value.strip()
            }
            methods = {
                "ligand": args.ligand_peft_method,
                "pocket": args.pocket_peft_method,
                "sequence": args.protein_peft_method,
            }
            if set(methods.values()) - {
                "none",
                "head_only",
                "lora_top2",
                "prefix_top2",
                "adapter_top2_b32",
                "layernorm_only",
            }:
                raise ValueError("unsupported P3 multibranch PEFT method")
            for branch, method in methods.items():
                freeze_head = bool(
                    getattr(
                        args,
                        {
                            "ligand": "ligand_peft_freeze_head",
                            "pocket": "pocket_peft_freeze_head",
                            "sequence": "protein_peft_freeze_head",
                        }[branch],
                        False,
                    )
                )
                if method == "head_only" and freeze_head:
                    raise ValueError(
                        "{} head-only requires a trainable projection head".format(branch)
                    )
                if method not in {"none", "head_only"} and not freeze_head:
                    raise ValueError(
                        "{} encoder PEFT requires a frozen projection head".format(branch)
                    )

            state = checkpoint_utils.load_checkpoint_to_cpu(args.p3_multibranch_parent_checkpoint)
            parent_model = state["model"]
            if cs_ippp_stage1_joint and any(
                name.startswith(("cs_ippp.", "pocket_set_mlp.")) for name in parent_model
            ):
                raise ValueError(
                    "Stage 1 joint PEFT requires original HypSeek without an aggregation head"
                )
            incompatible = model.load_state_dict(parent_model, strict=False)
            structural_names = model.expected_p3_multibranch_structural_parameter_names()
            aggregation_names = (
                {
                    name
                    for name in model.state_dict()
                    if name.startswith(("cs_ippp.", "pocket_set_mlp."))
                }
                if cs_ippp_stage1_joint
                else set()
            )
            allowed_missing = (structural_names | aggregation_names) - set(parent_model)
            missing = set(incompatible.missing_keys)
            unexpected = set(incompatible.unexpected_keys)
            if missing != allowed_missing or unexpected:
                raise RuntimeError(
                    "P3 multibranch parent mismatch: missing={} allowed={} unexpected={}".format(
                        sorted(missing), sorted(allowed_missing), sorted(unexpected)
                    )
                )
            model.configure_p3_multibranch_peft(
                train_branches, train_aggregation=cs_ippp_stage1_joint
            )
            expected_names = model.expected_p3_multibranch_peft_parameter_names(
                train_branches, train_aggregation=cs_ippp_stage1_joint
            )
            actual_names = {
                name for name, parameter in model.named_parameters() if parameter.requires_grad
            }
            if actual_names != expected_names:
                raise RuntimeError(
                    "P3 multibranch whitelist mismatch: missing={} extra={}".format(
                        sorted(expected_names - actual_names),
                        sorted(actual_names - expected_names),
                    )
                )
            aggregation_is_trainable = any(
                name.startswith(("pocket_set_mlp.", "cs_ippp.")) for name in actual_names
            )
            if aggregation_is_trainable != cs_ippp_stage1_joint:
                raise RuntimeError("aggregation trainability does not match the selected stage")

            if args.p3_multibranch_audit_path:

                audit_state = model.state_dict() if cs_ippp_stage1_joint else parent_model
                mlp_names = sorted(
                    name for name in audit_state if name.startswith("pocket_set_mlp.")
                )
                if not mlp_names:
                    raise RuntimeError("no aggregation MLP tensors available for audit")
                trainable_count_by_branch = {
                    "ligand": sum(
                        parameter.numel()
                        for name, parameter in model.named_parameters()
                        if name in actual_names and name.startswith(("mol_model.", "mol_project."))
                    ),
                    "pocket": sum(
                        parameter.numel()
                        for name, parameter in model.named_parameters()
                        if name in actual_names
                        and name.startswith(("pocket_model.", "pocket_project."))
                    ),
                    "sequence": sum(
                        parameter.numel()
                        for name, parameter in model.named_parameters()
                        if name in actual_names
                        and name.startswith(
                            ("protein_model.", "protein_project.", "protein_adapters.")
                        )
                    ),
                    "aggregation": sum(
                        parameter.numel()
                        for name, parameter in model.named_parameters()
                        if name in actual_names
                        and name.startswith(("pocket_set_mlp.", "pocket_attention_", "cs_ippp."))
                    ),
                }
                for branch in train_branches:
                    if trainable_count_by_branch[branch] == 0:
                        raise RuntimeError("{} has zero trainable parameters".format(branch))
                if cs_ippp_stage1_joint and trainable_count_by_branch["aggregation"] == 0:
                    raise RuntimeError("aggregation has zero trainable parameters")
                base_lr = args.lr[0] if isinstance(args.lr, (list, tuple)) else args.lr
                audit = {
                    "identity": (
                        "P3_STAGE1_JOINT_PEFT_PARAMETER_AUDIT_V1"
                        if cs_ippp_stage1_joint
                        else "P3_MULTIBRANCH_PEFT_PARAMETER_AUDIT_V1"
                    ),
                    "status": "PASS",
                    "parent_checkpoint": args.p3_multibranch_parent_checkpoint,
                    "present_methods": methods,
                    "train_branches": sorted(train_branches),
                    "trainable_parameter_names": sorted(actual_names),
                    "trainable_parameter_count": sum(
                        parameter.numel()
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    ),
                    "trainable_parameter_count_by_branch": trainable_count_by_branch,
                    "allowed_missing_keys": sorted(allowed_missing),
                    "unexpected_keys": sorted(unexpected),
                    "aggregation_mlp_frozen": not cs_ippp_stage1_joint,
                    "learning_rates": {
                        "ligand": args.p3_ligand_lr or base_lr,
                        "pocket": args.p3_pocket_lr or base_lr,
                        "sequence": args.p3_sequence_lr or base_lr,
                        "aggregation": args.p3_aggregation_lr or base_lr,
                    },
                    "seed": args.seed,
                    "alpha_pocket": args.alpha_poc,
                    "alpha_protein": args.alpha_prot,
                    "candidate_lmdb": args.p3_candidate_pocket_lmdb,
                }
                os.makedirs(os.path.dirname(args.p3_multibranch_audit_path), exist_ok=True)
                with open(args.p3_multibranch_audit_path, "w") as handle:
                    json.dump(audit, handle, indent=2, sort_keys=True)
        if args.p3_joint_pocket_sequence_peft:
            if not args.p3_multi_pocket or not args.p3_aggregation_mlp:
                raise ValueError("P3 joint PEFT requires multi-pocket mode and the residual MLP")
            if args.p3_aggregation_bottleneck != 512:
                raise ValueError("P3-v2 fixes the aggregation bottleneck at 512")
            if args.ligand_peft_method != "none":
                raise ValueError("the ligand branch must remain frozen in P3 joint PEFT")
            if args.protein_peft_method not in {"none", "layernorm_only"}:
                raise ValueError(
                    "P3 joint PEFT requires frozen protein or LayerNorm-only protein tuning"
                )
            pocket_freeze_head = getattr(args, "pocket_peft_freeze_head", False)
            if args.pocket_peft_method == "head_only":
                if pocket_freeze_head:
                    raise ValueError("head-only must train the original pocket head")
            elif args.pocket_peft_method != "none" and not pocket_freeze_head:
                raise ValueError("encoder PEFT methods must freeze the original pocket head")
            if args.p3_joint_parent_checkpoint is None:
                raise ValueError("--p3-joint-parent-checkpoint is required")
            state = checkpoint_utils.load_checkpoint_to_cpu(args.p3_joint_parent_checkpoint)
            incompatible = model.load_state_dict(state["model"], strict=False)
            allowed_missing = model.expected_p3_fusion_parameter_names()
            if args.pocket_peft_method == "lora_top2":
                allowed_missing |= {
                    name
                    for name, _ in model.named_parameters()
                    if name.startswith("pocket_model.") and name.endswith(("lora_A", "lora_B"))
                }
            elif args.pocket_peft_method == "adapter_top2_b32":
                allowed_missing |= {
                    name
                    for name, _ in model.named_parameters()
                    if name.startswith("pocket_model.encoder.adapters.")
                }
            missing = set(incompatible.missing_keys)
            unexpected = set(incompatible.unexpected_keys)
            if missing != allowed_missing or unexpected:
                raise RuntimeError(
                    "P3 joint parent mismatch: missing={} allowed={} unexpected={}".format(
                        sorted(missing), sorted(allowed_missing), sorted(unexpected)
                    )
                )
            model.configure_p3_joint_peft()
            expected_names = model.expected_p3_joint_peft_parameter_names()
            actual_names = {
                name for name, parameter in model.named_parameters() if parameter.requires_grad
            }
            if actual_names != expected_names:
                raise RuntimeError(
                    "P3 joint whitelist mismatch: missing={} extra={}".format(
                        sorted(expected_names - actual_names),
                        sorted(actual_names - expected_names),
                    )
                )
            if args.p3_joint_audit_path:
                scope_counts = {
                    "pocket": sum(
                        parameter.numel()
                        for name, parameter in model.named_parameters()
                        if name in actual_names
                        and name.startswith(("pocket_model.", "pocket_project."))
                    ),
                    "sequence_layernorm": sum(
                        parameter.numel()
                        for name, parameter in model.named_parameters()
                        if name in actual_names and name.startswith("protein_model.esm.")
                    ),
                    "aggregation": sum(
                        parameter.numel()
                        for name, parameter in model.named_parameters()
                        if name in actual_names
                        and name.startswith(("pocket_set_mlp.", "pocket_attention_", "cs_ippp."))
                    ),
                    "fusion": sum(
                        parameter.numel()
                        for name, parameter in model.named_parameters()
                        if name in actual_names and name.startswith("p3_fusion_log_")
                    ),
                }
                expected_sequence_count = (
                    24000 if args.protein_peft_method == "layernorm_only" else 0
                )
                if scope_counts["sequence_layernorm"] != expected_sequence_count:
                    raise RuntimeError(
                        "sequence trainable parameter count must be {}".format(
                            expected_sequence_count
                        )
                    )
                if scope_counts["fusion"] != 2:
                    raise RuntimeError(
                        "learnable fusion must contain exactly two scalar parameters"
                    )
                audit = {
                    "paradigm": "P3_v2_candidate_pocket_set_plus_sequence_plus_ligand",
                    "pocket_method": args.pocket_peft_method,
                    "freeze_original_pocket_head": pocket_freeze_head,
                    "frozen_ligand_branch": True,
                    "sequence_tuning": (
                        "esm_hidden_path_layernorm_only"
                        if args.protein_peft_method == "layernorm_only"
                        else "fully_frozen"
                    ),
                    "aggregation": "feature_{}_then_128_512_128_residual_mlp".format(
                        args.p3_pooling
                    ),
                    "parent_checkpoint": args.p3_joint_parent_checkpoint,
                    "candidate_lmdb": args.p3_candidate_pocket_lmdb,
                    "max_pockets": args.p3_max_pockets,
                    "learning_rates": {
                        "pocket": args.p3_pocket_lr
                        or (args.lr[0] if isinstance(args.lr, list) else args.lr),
                        "sequence_layernorm": (
                            args.p3_sequence_ln_lr
                            if args.protein_peft_method == "layernorm_only"
                            else None
                        ),
                        "aggregation": args.p3_aggregation_lr,
                        "fusion": args.p3_fusion_lr,
                    },
                    "training_objective": {
                        "alpha_pocket": args.alpha_poc,
                        "alpha_protein": args.alpha_prot,
                        "contrastive_weight": args.contras_weight,
                        "molecule_contrastive_weight": args.mol_weight,
                        "ranking_weight": args.rank_weight,
                        "lambda_het": args.lambda_het,
                    },
                    "trainable_parameter_count_by_scope": scope_counts,
                    "initial_fusion_scales": {"pocket": 1.0, "sequence": 1.0},
                    "trainable_parameter_names": sorted(actual_names),
                }
                os.makedirs(os.path.dirname(args.p3_joint_audit_path), exist_ok=True)
                with open(args.p3_joint_audit_path, "w") as handle:
                    json.dump(audit, handle, indent=2, sort_keys=True)
        if args.p3_aggregation_only_finetune:
            if not args.p3_multi_pocket:
                raise ValueError("--p3-aggregation-only-finetune requires --p3-multi-pocket")
            if not args.p3_aggregation_mlp:
                raise ValueError("--p3-aggregation-only-finetune requires --p3-aggregation-mlp")
            if args.p3_aggregation_parent_checkpoint is None:
                raise ValueError("--p3-aggregation-parent-checkpoint is required")
            print(
                "load P3 aggregation parent checkpoint from...",
                args.p3_aggregation_parent_checkpoint,
            )
            state = checkpoint_utils.load_checkpoint_to_cpu(args.p3_aggregation_parent_checkpoint)
            if cs_ippp_tuning:
                incompatible = model.initialize_cs_ippp_from_hypseek(state["model"])
            else:
                incompatible = model.load_state_dict(state["model"], strict=False)
            allowed_missing = model.expected_p3_aggregation_parameter_names()
            missing = set(incompatible.missing_keys)
            unexpected = set(incompatible.unexpected_keys)
            parent_contains_aggregation = not any(
                name.startswith("pocket_set_mlp.") for name in missing
            )
            if not cs_ippp_tuning and (missing not in (set(), allowed_missing) or unexpected):
                raise RuntimeError(
                    "P3 parent checkpoint mismatch: missing={} allowed={} or [] unexpected={}".format(
                        sorted(missing), sorted(allowed_missing), sorted(unexpected)
                    )
                )
            model.configure_p3_aggregation_only()
            expected_names = model.expected_p3_aggregation_parameter_names()
            actual_names = {
                name for name, parameter in model.named_parameters() if parameter.requires_grad
            }
            if actual_names != expected_names:
                raise RuntimeError(
                    "P3 aggregation whitelist mismatch: missing={} extra={}".format(
                        sorted(expected_names - actual_names),
                        sorted(actual_names - expected_names),
                    )
                )
            trainable_count = sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            )
            expected_count = (
                128 * args.p3_aggregation_bottleneck
                + args.p3_aggregation_bottleneck
                + args.p3_aggregation_bottleneck * 128
                + 128
                + (1 if args.p3_pooling == "adaptive_max_mean" else 0)
            )
            if cs_ippp_tuning:
                expected_count += sum(p.numel() for p in model.cs_ippp.parameters())
            if trainable_count != expected_count:
                raise RuntimeError(
                    "P3 trainable parameter count {} != expected {}".format(
                        trainable_count, expected_count
                    )
                )
            if args.p3_aggregation_audit_path:
                initial_head_path = os.path.join(
                    os.path.dirname(args.p3_aggregation_audit_path),
                    "initial_head_state.pt",
                )
                os.makedirs(
                    os.path.dirname(args.p3_aggregation_audit_path),
                    exist_ok=True,
                )
                torch.save(
                    {
                        "identity": "ALLOMIT_MAX_B512_EARLY_INITIAL_HEAD_V1",
                        "head_state": {
                            name: parameter.detach().float().cpu().clone()
                            for name, parameter in model.state_dict().items()
                            if name in actual_names
                            or (cs_ippp_tuning and name.startswith("cs_ippp."))
                        },
                    },
                    initial_head_path,
                )

                audit = {
                    "paradigm": "P3_multi_pocket_set_MIL",
                    "full_three_branch_training": False,
                    "frozen_forward_branches": [
                        "pocket_encoder",
                        "pocket_project",
                        "ligand_branch",
                        "protein_branch",
                    ],
                    "aggregation": "feature_{}_then_residual_mlp".format(args.p3_pooling),
                    "aggregation_space": "euclidean_128_before_hyperbolic_exp_map",
                    "parent_checkpoint": args.p3_aggregation_parent_checkpoint,
                    "parent_contains_trained_aggregation": parent_contains_aggregation,
                    "candidate_lmdb": args.p3_candidate_pocket_lmdb,
                    "max_pockets": args.p3_max_pockets,
                    "pocket_encode_chunk_size": args.p3_pocket_encode_chunk_size,
                    "trainable_parameter_count": trainable_count,
                    "trainable_parameter_names": sorted(actual_names),
                    "initial_head_state": initial_head_path,
                    "learning_rates": {"aggregation": args.p3_aggregation_lr},
                    "training_objective": {
                        "alpha_pocket": args.alpha_poc,
                        "alpha_protein": args.alpha_prot,
                        "contrastive_weight": args.contras_weight,
                        "molecule_contrastive_weight": args.mol_weight,
                        "ranking_weight": args.rank_weight,
                        "lambda_het": args.lambda_het,
                        "p3_early_enrichment_loss": args.p3_early_enrichment_loss,
                        "p3_hard_negative_k": args.p3_hard_negative_k,
                        "p3_hard_negative_margin": args.p3_hard_negative_margin,
                        "p3_weak_anchor_weight": args.p3_weak_anchor_weight,
                    },
                    "site_aware_label_train": args.site_aware_label_train,
                    "site_aware_label_valid": args.site_aware_label_valid,
                    "sampler_config": args.sampler_config,
                    "sampler_type": args.sampler_type,
                }
                if ligand_score_aggregation:
                    audit.update(
                        {
                            "paradigm": "P3_ligand_conditioned_score_level_MIL",
                            "aggregation": "complete_pocket_ligand_scores_then_cs_ippp_entmax",
                            "aggregation_space": "scalar_score_level_after_hyperbolic_map",
                            "pocket_residual_mlp_scope": "per_complete_pocket_before_scoring",
                            "ligand_conditioned": True,
                            "site_teacher_used": False,
                            "pocket_cone_geometry_used": False,
                            "cone_geometry_source": "frozen_sequence_branch",
                        }
                    )
                if cs_ippp_tuning:
                    shared_lr = args.lr[0] if isinstance(args.lr, (list, tuple)) else args.lr
                    audit["learning_rates"] = {"pooler": shared_lr, "residual_mlp": shared_lr}
                    audit["cs_ippp"] = {
                        "context": "LayerNorm values; mean; population std; relative gated scorer",
                        "hidden_dim": args.p3_cs_ippp_hidden,
                        "temperature": float(model.cs_ippp.temperature),
                        "normalizer": "entmax15",
                        "values": "original projected pocket embeddings",
                        "new_pooler_initialized": bool(missing),
                        "stage": "stage1_from_original_hypseek",
                        "residual_mlp_initialization": "new; zero final projection",
                        "pooler_initialization": "new; zero scorer output; uniform weights",
                    }
                    if ligand_score_aggregation:
                        audit["cs_ippp"].update(
                            {
                                "values": "complete-pocket hyperbolic dot scores per ligand",
                                "ligand_compatibility": "per-ligand candidate-standardized score",
                                "score_aggregation": "entmax-weighted scalar sum",
                                "pooler_initialization": "new zero structural prior; ligand-conditioned compatibility active",
                            }
                        )
                if args.p3_pooling == "adaptive_max_mean":
                    audit["adaptive_max_mean"] = {
                        "formula": "lambda * feature_max + (1 - lambda) * feature_mean",
                        "lambda_constraint": "sigmoid",
                        "lambda_initial": args.p3_max_mean_lambda_init,
                        "lambda_learnable": True,
                        "lambda_parameter": "p3_max_mean_lambda_logit",
                    }
                with open(args.p3_aggregation_audit_path, "w") as handle:
                    json.dump(audit, handle, indent=2, sort_keys=True)
            print(
                "P3 aggregation-only trainable={} names={}".format(
                    trainable_count, sorted(actual_names)
                )
            )

        if (
            not args.p3_joint_pocket_sequence_peft
            and args.pocket_peft_parent_checkpoint is not None
        ):
            print("load pocket PEFT parent checkpoint from...", args.pocket_peft_parent_checkpoint)
            state = checkpoint_utils.load_checkpoint_to_cpu(args.pocket_peft_parent_checkpoint)
            incompatible = model.load_state_dict(state["model"], strict=False)
            allowed_missing = set()
            if args.pocket_peft_method == "lora_top2":
                allowed_missing = {
                    name
                    for name, _ in model.named_parameters()
                    if name.startswith("pocket_model.") and name.endswith(("lora_A", "lora_B"))
                }
            elif args.pocket_peft_method == "adapter_top2_b32":
                allowed_missing = {
                    name
                    for name, _ in model.named_parameters()
                    if name.startswith("pocket_model.encoder.adapters.")
                }
            missing = set(incompatible.missing_keys)
            unexpected = set(incompatible.unexpected_keys)
            if missing != allowed_missing or unexpected:
                raise RuntimeError(
                    "pocket PEFT parent checkpoint mismatch: missing={} allowed={} unexpected={}".format(
                        sorted(missing), sorted(allowed_missing), sorted(unexpected)
                    )
                )

        # Protein PEFT: load parent checkpoint (same as ligand/pocket loading)
        if (
            not args.p3_joint_pocket_sequence_peft
            and args.protein_peft_parent_checkpoint is not None
        ):
            print(
                "load protein PEFT parent checkpoint from...", args.protein_peft_parent_checkpoint
            )
            state = checkpoint_utils.load_checkpoint_to_cpu(args.protein_peft_parent_checkpoint)
            incompatible = model.load_state_dict(state["model"], strict=False)
            allowed_missing = set()
            if args.protein_peft_method == "lora_top2":
                allowed_missing = {
                    name
                    for name, _ in model.named_parameters()
                    if name.startswith("protein_model.") and name.endswith(("lora_A", "lora_B"))
                }
            missing = set(incompatible.missing_keys)
            unexpected = set(incompatible.unexpected_keys)
            if missing != allowed_missing or unexpected:
                raise RuntimeError(
                    "protein PEFT parent checkpoint mismatch: missing={} allowed={} unexpected={}".format(
                        sorted(missing), sorted(allowed_missing), sorted(unexpected)
                    )
                )

        if args.ligand_peft_parent_checkpoint is not None:
            print("load ligand PEFT parent checkpoint from...", args.ligand_peft_parent_checkpoint)
            state = checkpoint_utils.load_checkpoint_to_cpu(args.ligand_peft_parent_checkpoint)
            incompatible = model.load_state_dict(state["model"], strict=False)
            allowed_missing = set()
            if args.ligand_peft_method == "lora_top2":
                allowed_missing = {
                    name
                    for name, _ in model.named_parameters()
                    if name.endswith(("lora_A", "lora_B"))
                }
            elif args.ligand_peft_method == "adapter_top2_b32":
                allowed_missing = {
                    name
                    for name, _ in model.named_parameters()
                    if name.startswith("mol_model.encoder.adapters.")
                }
            missing = set(incompatible.missing_keys)
            unexpected = set(incompatible.unexpected_keys)
            if missing != allowed_missing or unexpected:
                raise RuntimeError(
                    "PEFT parent checkpoint mismatch: missing={} allowed={} unexpected={}".format(
                        sorted(missing), sorted(allowed_missing), sorted(unexpected)
                    )
                )

        if args.finetune_mol_model is not None:
            print("load pretrain model weight from...", args.finetune_mol_model)
            state = checkpoint_utils.load_checkpoint_to_cpu(
                args.finetune_mol_model,
            )
            model.mol_model.load_state_dict(state["model"], strict=False)

        if args.finetune_pocket_model is not None:
            print("load pretrain model weight from...", args.finetune_pocket_model)
            state = checkpoint_utils.load_checkpoint_to_cpu(
                args.finetune_pocket_model,
            )
            model.pocket_model.load_state_dict(state["model"], strict=False)

        if args.restore_model is not None:
            print("load pretrain model weight from...", args.restore_model)
            state = checkpoint_utils.load_checkpoint_to_cpu(
                args.restore_model,
            )
            model.load_state_dict(state["model"], strict=False)

        if args.pocket_only_finetune:
            for parameter in model.protein_model.parameters():
                parameter.requires_grad = False
            for parameter in model.protein_project.parameters():
                parameter.requires_grad = False

        if (
            args.ligand_peft_method != "none"
            and not args.p3_multibranch_peft
            and not args.p3_stage1_joint_peft
            and not cs_ippp_tuning
        ):
            if args.ligand_peft_parent_checkpoint is None:
                raise ValueError("--ligand-peft-parent-checkpoint is required")
            ligand_freeze_head = getattr(args, "ligand_peft_freeze_head", False)
            if ligand_freeze_head and args.ligand_peft_method == "head_only":
                raise ValueError("head_only cannot be combined with --ligand-peft-freeze-head")
            model.configure_ligand_peft()
            expected_names = model.expected_ligand_peft_parameter_names()
            actual_names = {
                name for name, parameter in model.named_parameters() if parameter.requires_grad
            }
            if actual_names != expected_names:
                raise RuntimeError(
                    "ligand PEFT whitelist mismatch: missing={} extra={}".format(
                        sorted(expected_names - actual_names), sorted(actual_names - expected_names)
                    )
                )
            trainable_count = sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            )
            expected_counts = {
                "head_only": 328320,
                "lora_top2": 344704,
                "bitfit": 414016,
                "adapter_top2_b32": 394944,
                "unfreeze_last1": 3480704,
            }
            if ligand_freeze_head:
                expected_counts = {
                    "lora_top2": 16384,
                    "bitfit": 85696,
                    "adapter_top2_b32": 66624,
                    "unfreeze_last1": 3152384,
                }
            if trainable_count != expected_counts[args.ligand_peft_method]:
                raise RuntimeError(
                    "trainable parameter count {} != expected {}".format(
                        trainable_count, expected_counts[args.ligand_peft_method]
                    )
                )
            if args.ligand_peft_audit_path:

                audit = {
                    "method": args.ligand_peft_method,
                    "freeze_original_ligand_head": ligand_freeze_head,
                    "seed": args.ligand_peft_seed,
                    "parent_checkpoint": args.ligand_peft_parent_checkpoint,
                    "trainable_parameter_count": trainable_count,
                    "reference_model_parameter_count": 129607729,
                    "trainable_fraction": trainable_count / 129607729,
                    "trainable_parameter_names": sorted(actual_names),
                    "frozen_parameter_count": sum(
                        parameter.numel()
                        for parameter in model.parameters()
                        if not parameter.requires_grad
                    ),
                    "site_aware_label_train": args.site_aware_label_train,
                    "site_aware_label_valid": args.site_aware_label_valid,
                    "sampler_config": args.sampler_config,
                }
                os.makedirs(os.path.dirname(args.ligand_peft_audit_path), exist_ok=True)
                with open(args.ligand_peft_audit_path, "w") as handle:
                    json.dump(audit, handle, indent=2, sort_keys=True)
            print(
                "ligand PEFT method={} trainable={} ({:.6%})".format(
                    args.ligand_peft_method, trainable_count, trainable_count / 129607729
                )
            )
            for name in sorted(actual_names):
                print("PEFT_TRAINABLE", name)

        if (
            args.pocket_peft_method != "none"
            and not args.p3_joint_pocket_sequence_peft
            and not args.p3_multibranch_peft
            and not args.p3_stage1_joint_peft
            and not cs_ippp_tuning
        ):
            if args.pocket_peft_parent_checkpoint is None:
                raise ValueError("--pocket-peft-parent-checkpoint is required")
            if args.ligand_peft_method != "none":
                raise ValueError("ligand and pocket PEFT cannot be active in the same isolated run")
            pocket_freeze_head = getattr(args, "pocket_peft_freeze_head", False)
            if pocket_freeze_head and args.pocket_peft_method == "head_only":
                raise ValueError("head_only cannot be combined with --pocket-peft-freeze-head")
            model.configure_pocket_peft()
            expected_names = model.expected_pocket_peft_parameter_names()
            actual_names = {
                name for name, parameter in model.named_parameters() if parameter.requires_grad
            }
            if actual_names != expected_names:
                raise RuntimeError(
                    "pocket PEFT whitelist mismatch: missing={} extra={}".format(
                        sorted(expected_names - actual_names), sorted(actual_names - expected_names)
                    )
                )
            trainable_count = sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            )
            # LoRA is applied to the QKV projection in the top two pocket layers.
            # Each layer has r * d parameters in A and 3d * r parameters in B.
            lora_top2_count = 8 * args.pocket.encoder_embed_dim * args.pocket_lora_rank
            expected_counts = {
                "head_only": 328320,
                "lora_top2": 328320 + lora_top2_count,
                "bitfit": 414016,
                "adapter_top2_b32": 394944,
                "unfreeze_last1": 3480704,
            }
            if pocket_freeze_head:
                expected_counts = {
                    "lora_top2": lora_top2_count,
                    "bitfit": 85696,
                    "adapter_top2_b32": 66624,
                    "unfreeze_last1": 3152384,
                }
            if trainable_count != expected_counts[args.pocket_peft_method]:
                raise RuntimeError(
                    "pocket trainable parameter count {} != expected {}".format(
                        trainable_count, expected_counts[args.pocket_peft_method]
                    )
                )
            if args.pocket_peft_audit_path:

                audit = {
                    "method": args.pocket_peft_method,
                    "freeze_original_pocket_head": pocket_freeze_head,
                    "seed": args.pocket_peft_seed,
                    "parent_checkpoint": args.pocket_peft_parent_checkpoint,
                    "trainable_parameter_count": trainable_count,
                    "reference_model_parameter_count": 129607729,
                    "trainable_fraction": trainable_count / 129607729,
                    "trainable_parameter_names": sorted(actual_names),
                    "frozen_parameter_count": sum(
                        parameter.numel()
                        for parameter in model.parameters()
                        if not parameter.requires_grad
                    ),
                    "site_aware_label_train": args.site_aware_label_train,
                    "site_aware_label_valid": args.site_aware_label_valid,
                    "sampler_config": args.sampler_config,
                    "contrastive_weight": args.contras_weight,
                    "molecule_contrastive_weight": args.mol_weight,
                    "ranking_weight": args.rank_weight,
                    "lambda_het": args.lambda_het,
                }
                os.makedirs(os.path.dirname(args.pocket_peft_audit_path), exist_ok=True)
                with open(args.pocket_peft_audit_path, "w") as handle:
                    json.dump(audit, handle, indent=2, sort_keys=True)
            print(
                "pocket PEFT method={} trainable={} ({:.6%})".format(
                    args.pocket_peft_method, trainable_count, trainable_count / 129607729
                )
            )
            for name in sorted(actual_names):
                print("PEFT_TRAINABLE", name)

        if (
            args.protein_peft_method != "none"
            and not args.p3_joint_pocket_sequence_peft
            and not args.p3_multibranch_peft
            and not args.p3_stage1_joint_peft
            and not cs_ippp_tuning
        ):
            if args.protein_peft_parent_checkpoint is None:
                raise ValueError("--protein-peft-parent-checkpoint is required")
            if not args.protein_only_finetune:
                raise ValueError("protein PEFT requires --protein-only-finetune")
            protein_freeze_head = getattr(args, "protein_peft_freeze_head", False)
            if protein_freeze_head and args.protein_peft_method == "head_only":
                raise ValueError("head_only cannot be combined with --protein-peft-freeze-head")
            model.configure_protein_peft()
            expected_names = model.expected_protein_peft_parameter_names()
            actual_names = {
                name for name, parameter in model.named_parameters() if parameter.requires_grad
            }
            if actual_names != expected_names:
                raise RuntimeError(
                    "protein PEFT whitelist mismatch: missing={} extra={}".format(
                        sorted(expected_names - actual_names),
                        sorted(actual_names - expected_names),
                    )
                )
            trainable_count = sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            )
            total_count = sum(parameter.numel() for parameter in model.parameters())
            if trainable_count == 0:
                raise RuntimeError("protein PEFT has no trainable parameters")
            if args.protein_peft_audit_path:

                audit = {
                    "branch": "protein",
                    "method": args.protein_peft_method,
                    "freeze_original_protein_head": protein_freeze_head,
                    "sequence_policy": "N-terminal 510 residues plus ESM special tokens",
                    "strict_sequence_only_forward": True,
                    "seed": args.protein_peft_seed,
                    "parent_checkpoint": args.protein_peft_parent_checkpoint,
                    "trainable_parameter_count": trainable_count,
                    "reference_model_parameter_count": total_count,
                    "trainable_fraction": trainable_count / total_count,
                    "trainable_parameter_names": sorted(actual_names),
                    "frozen_parameter_count": total_count - trainable_count,
                    "site_aware_label_train": args.site_aware_label_train,
                    "site_aware_label_valid": args.site_aware_label_valid,
                    "sampler_config": args.sampler_config,
                    "contrastive_weight": args.contras_weight,
                    "molecule_contrastive_weight": args.mol_weight,
                    "ranking_weight": args.rank_weight,
                    "lambda_het": args.lambda_het,
                }
                os.makedirs(os.path.dirname(args.protein_peft_audit_path), exist_ok=True)
                with open(args.protein_peft_audit_path, "w") as handle:
                    json.dump(audit, handle, indent=2, sort_keys=True)
            print(
                "protein PEFT method={} trainable={} ({:.6%})".format(
                    args.protein_peft_method,
                    trainable_count,
                    trainable_count / total_count,
                )
            )
            for name in sorted(actual_names):
                print("PEFT_TRAINABLE", name)

        return model

    def train_step(self, sample, model, loss, optimizer, update_num, ignore_grad=False):
        """
        Do forward and backward, and return the loss as computed by *loss*
        for the given *model* and *sample*.

        Args:
            sample (dict): the mini-batch. The format is defined by the
                :class:`~unicore.data.UnicoreDataset`.
            model (~unicore.models.BaseUnicoreModel): the model
            loss (~unicore.losses.UnicoreLoss): the loss
            optimizer (~unicore.optim.UnicoreOptimizer): the optimizer
            update_num (int): the current update
            ignore_grad (bool): multiply loss by 0 if this is set to True

        Returns:
            tuple:
                - the loss
                - the sample size, which is used as the denominator for the
                  gradient
                - logging outputs to display while training
        """

        model.train()
        model.set_num_updates(update_num)
        with torch.autograd.profiler.record_function("forward"):
            loss, sample_size, logging_output = loss(model, sample)
        if ignore_grad:
            loss *= 0
        with torch.autograd.profiler.record_function("backward"):
            optimizer.backward(loss)
        ligand_active = getattr(self.args, "ligand_peft_method", "none") != "none"
        pocket_active = getattr(self.args, "pocket_peft_method", "none") != "none"
        protein_active = getattr(self.args, "protein_peft_method", "none") != "none"
        joint_active = bool(getattr(self.args, "p3_joint_pocket_sequence_peft", False))
        stage1_joint_active = bool(getattr(self.args, "p3_stage1_joint_peft", False))
        multibranch_active = (
            bool(getattr(self.args, "p3_multibranch_peft", False)) or stage1_joint_active
        )
        aggregation_active = bool(getattr(self.args, "p3_aggregation_only_finetune", False))
        audit_path = (
            self.args.p3_multibranch_audit_path
            if multibranch_active
            else (
                self.args.p3_aggregation_audit_path
                if aggregation_active
                else (
                    self.args.p3_joint_audit_path
                    if joint_active
                    else (
                        self.args.protein_peft_audit_path
                        if protein_active
                        else (
                            self.args.pocket_peft_audit_path
                            if pocket_active
                            else self.args.ligand_peft_audit_path
                        )
                    )
                )
            )
        )
        if (
            ligand_active
            or pocket_active
            or protein_active
            or joint_active
            or multibranch_active
            or aggregation_active
        ) and audit_path:
            gradient_path = os.path.join(os.path.dirname(audit_path), "gradient_audit.json")
            if not os.path.exists(gradient_path):
                frozen_with_grad = []
                trainable_nonfinite = []
                trainable_nonzero = []
                for name, parameter in model.named_parameters():
                    if not parameter.requires_grad and parameter.grad is not None:
                        frozen_with_grad.append(name)
                    if parameter.requires_grad and parameter.grad is not None:
                        if not torch.isfinite(parameter.grad).all():
                            trainable_nonfinite.append(name)
                        if torch.count_nonzero(parameter.grad).item() > 0:
                            trainable_nonzero.append(name)
                trainable_nonzero_by_branch = {
                    "ligand": sorted(
                        name
                        for name in trainable_nonzero
                        if name.startswith(("mol_model.", "mol_project."))
                    ),
                    "pocket": sorted(
                        name
                        for name in trainable_nonzero
                        if name.startswith(("pocket_model.", "pocket_project."))
                    ),
                    "sequence": sorted(
                        name
                        for name in trainable_nonzero
                        if name.startswith(
                            ("protein_model.", "protein_project.", "protein_adapters.")
                        )
                    ),
                    "aggregation": sorted(
                        name
                        for name in trainable_nonzero
                        if name.startswith(("pocket_set_mlp.", "pocket_attention_", "cs_ippp."))
                    ),
                    "fusion": sorted(
                        name for name in trainable_nonzero if name.startswith("p3_fusion_log_")
                    ),
                }
                required_nonzero_branches = set()
                if multibranch_active:
                    required_nonzero_branches = {
                        value.strip()
                        for value in self.args.p3_multibranch_train_branches.split(",")
                        if value.strip()
                    }
                    if stage1_joint_active:
                        required_nonzero_branches.add("aggregation")
                elif joint_active:
                    required_nonzero_branches = {"aggregation", "fusion"}
                    if self.args.pocket_peft_method != "none":
                        required_nonzero_branches.add("pocket")
                    if self.args.protein_peft_method == "layernorm_only":
                        required_nonzero_branches.add("sequence")
                missing_nonzero_branches = sorted(
                    branch
                    for branch in required_nonzero_branches
                    if not trainable_nonzero_by_branch[branch]
                )
                status_pass = (
                    not frozen_with_grad
                    and not trainable_nonfinite
                    and bool(trainable_nonzero)
                    and not missing_nonzero_branches
                    and bool(torch.isfinite(loss.detach()).all())
                )
                payload = {
                    "status": "PASS" if status_pass else "FAIL",
                    "branch": (
                        ("p3_stage1_joint" if stage1_joint_active else "p3_multibranch")
                        if multibranch_active
                        else (
                            "p3_aggregation"
                            if aggregation_active
                            else (
                                "p3_joint"
                                if joint_active
                                else (
                                    "protein"
                                    if protein_active
                                    else ("pocket" if pocket_active else "ligand")
                                )
                            )
                        )
                    ),
                    "method": (
                        "residual_mlp"
                        if aggregation_active
                        else (
                            self.args.protein_peft_method
                            if protein_active
                            else (
                                self.args.pocket_peft_method
                                if pocket_active
                                else self.args.ligand_peft_method
                            )
                        )
                    ),
                    "seed": (
                        self.args.seed
                        if aggregation_active
                        else (
                            self.args.protein_peft_seed
                            if protein_active
                            else (
                                self.args.pocket_peft_seed
                                if pocket_active
                                else self.args.ligand_peft_seed
                            )
                        )
                    ),
                    "update_num": update_num,
                    "loss_finite": bool(torch.isfinite(loss.detach()).all()),
                    "frozen_parameters_with_grad": frozen_with_grad,
                    "trainable_parameters_with_nonfinite_grad": trainable_nonfinite,
                    "trainable_parameters_with_nonzero_grad": sorted(trainable_nonzero),
                    "trainable_parameters_with_nonzero_grad_by_branch": trainable_nonzero_by_branch,
                    "required_nonzero_branches": sorted(required_nonzero_branches),
                    "missing_nonzero_branches": missing_nonzero_branches,
                }
                with open(gradient_path, "w") as handle:
                    json.dump(payload, handle, indent=2, sort_keys=True)
        return loss, sample_size, logging_output

    def valid_step(self, sample, model, loss, test=False):
        model.eval()
        with torch.no_grad():
            loss, sample_size, logging_output = loss(model, sample)
        return loss, sample_size, logging_output
