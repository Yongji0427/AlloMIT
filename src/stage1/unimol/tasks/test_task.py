"""AlloVSBench screening with candidate pockets, protein sequences and ligands."""

# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import json
import logging
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import unicore
import unicore.utils
from tqdm import tqdm
from unicore import checkpoint_utils
from unicore.data import (
    AppendTokenDataset,
    Dictionary,
    FromNumpyDataset,
    LMDBDataset,
    NestedDictionaryDataset,
    PrependTokenDataset,
    RawArrayDataset,
    RightPadDataset,
    RightPadDataset2D,
    TokenizeDataset,
)
from unicore.tasks import UnicoreTask, register_task

from unimol.data import (
    AffinityMolDataset,
    AffinityPocketDataset,
    CroppingPocketDataset,
    DistanceDataset,
    EdgeTypeDataset,
    KeyDataset,
    LengthDataset,
    NormalizeDataset,
    PrependAndAppend2DDataset,
    RemoveHydrogenDataset,
    RemoveHydrogenPocketDataset,
    RightPadDatasetCoord,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@register_task("test_task")
class ContrasRankTest(UnicoreTask):
    """Rank ligands for each target with the selected AlloMIT checkpoint."""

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
            "--max-pocket-atoms",
            type=int,
            default=256,
            help="selected maximum number of atoms in a pocket",
        )
        parser.add_argument("--p3-candidate-pocket-lmdb", default=None, type=str)
        parser.add_argument("--p3-max-pockets", default=10, type=int)
        parser.add_argument("--alpha-poc", default=1.0, type=float)
        parser.add_argument("--alpha-prot", default=1.0, type=float)
        parser.add_argument("--allomit-aggregation-head-state", default=None, type=str)

    def __init__(self, args, dictionary, pocket_dictionary):
        super().__init__(args)
        self.dictionary = dictionary
        self.pocket_dictionary = pocket_dictionary
        self.seed = args.seed
        # add mask token
        self.mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
        self.pocket_mask_idx = pocket_dictionary.add_symbol("[MASK]", is_special=True)

    @classmethod
    def setup_task(cls, args, **kwargs):
        mol_dictionary = Dictionary.load(os.path.join(PROJECT_ROOT, "vocab", "dict_mol.txt"))
        pocket_dictionary = Dictionary.load(os.path.join(PROJECT_ROOT, "vocab", "dict_pkt.txt"))
        logger.info("ligand dictionary: {} types".format(len(mol_dictionary)))
        logger.info("pocket dictionary: {} types".format(len(pocket_dictionary)))
        return cls(args, mol_dictionary, pocket_dictionary)

    def load_mols_dataset(self, data_path, atoms, coords, **kwargs):

        dataset = LMDBDataset(data_path)
        label_dataset = KeyDataset(dataset, "label")
        dataset = AffinityMolDataset(
            dataset,
            self.args.seed,
            atoms,
            coords,
            False,
        )

        smi_dataset = KeyDataset(dataset, "smi")
        mol_dataset = KeyDataset(dataset, "mol")

        def PrependAndAppend(dataset, pre_token, app_token):
            dataset = PrependTokenDataset(dataset, pre_token)
            return AppendTokenDataset(dataset, app_token)

        dataset = RemoveHydrogenDataset(dataset, "atoms", "coordinates", True, True)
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
            "target": RawArrayDataset(label_dataset),
            "mol_len": RawArrayDataset(len_dataset),
            "mol": RawArrayDataset(mol_dataset),
        }

        nest_dataset = NestedDictionaryDataset(in_datasets)
        return nest_dataset

    def load_pockets_dataset(self, data_path, **kwargs):

        dataset = LMDBDataset(data_path)

        dataset = AffinityPocketDataset(
            dataset, self.args.seed, "pocket_atoms", "pocket_coordinates", False, "pocket"
        )
        poc_dataset = KeyDataset(dataset, "pocket")
        resname_dataset = KeyDataset(dataset, "pocket_residue_name")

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
        dataset = CroppingPocketDataset(
            dataset,
            self.seed,
            "pocket_atoms",
            "pocket_coordinates",
            self.args.max_pocket_atoms,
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
                "pocket_residue_names": RawArrayDataset(resname_dataset),
                "pocket_name": RawArrayDataset(poc_dataset),
                "pocket_len": RawArrayDataset(len_dataset),
            },
        )
        return nest_dataset

    def build_model(self, args):
        from unicore import models

        model = models.build_model(args, self)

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

        return model

    def _allovsbench_encode_panel(self, model, package_root, relative_lmdb_path):
        mol_path = os.path.join(package_root, relative_lmdb_path)
        mol_dataset = self.load_mols_dataset(mol_path, "atoms", "coordinates")
        mol_loader = torch.utils.data.DataLoader(
            mol_dataset,
            batch_size=self.args.batch_size,
            num_workers=max(0, int(getattr(self.args, "num_workers", 0))),
            collate_fn=mol_dataset.collater,
        )
        reps, smiles, labels = [], [], []
        for sample in tqdm(
            mol_loader, desc=f"AlloVSBench panel {Path(relative_lmdb_path).parent.name}"
        ):
            sample = unicore.utils.move_to_cuda(sample)
            reps.append(model.mol_forward(**sample["net_input"]).detach().cpu().numpy())
            smiles.extend(str(x) for x in sample["smi_name"])
            labels.extend(sample["target"].detach().cpu().numpy().astype(np.int32).tolist())
        if not reps:
            raise ValueError(f"Empty AlloVSBench ligand panel: {relative_lmdb_path}")
        return (
            np.concatenate(reps, axis=0).astype(np.float32, copy=False),
            np.asarray(smiles),
            np.asarray(labels, dtype=np.int32),
        )

    def test_p3_multi_pocket(self, model, **kwargs):
        """P3: candidate pocket set + sequence + ligand, without truth at input."""
        package_root = Path(self.args.data).resolve()
        query_path = package_root / "manifests" / "queries.parquet"
        ligand_path = package_root / "manifests" / "ligands.parquet"
        candidate_path = Path(self.args.p3_candidate_pocket_lmdb or "")
        for path in (query_path, ligand_path, candidate_path):
            if not path.exists():
                raise FileNotFoundError(path)
        if self.args.p3_max_pockets <= 0:
            raise ValueError("--p3-max-pockets must be positive")
        use_protein = float(self.args.alpha_prot) != 0.0
        ligand_score_aggregation = bool(getattr(self.args, "p3_ligand_score_aggregation", False))
        if ligand_score_aggregation and self.args.p3_pooling != "cs_ippp":
            raise ValueError("ligand score aggregation requires CS-IPPP")

        queries = pd.read_parquet(query_path).sort_values("target_case_id")
        ligands = pd.read_parquet(ligand_path)
        if (
            queries.empty
            or queries["target_case_id"].isna().any()
            or queries["target_case_id"].duplicated().any()
        ):
            raise ValueError("P3 target queries must be nonempty and unique")

        raw_candidates = LMDBDataset(str(candidate_path))
        forbidden_truth_fields = {
            "site_type",
            "truth_overlap",
            "truth_site",
            "oracle_label",
            "is_allosteric",
        }
        ranked_candidates = defaultdict(list)
        for item in raw_candidates:
            leaked = forbidden_truth_fields & set(item)
            if leaked or item.get("contains_truth_annotation", False):
                raise ValueError(
                    "P3 candidate LMDB contains offline truth: fields={} key={}".format(
                        sorted(leaked), item.get("candidate_pocket_key")
                    )
                )
            key = str(item.get("candidate_pocket_key") or item["pocket"])
            ranked_candidates[str(item["uniprot"])].append((int(item["fpocket_rank"]), key))

        pocket_dataset = self.load_pockets_dataset(str(candidate_path))
        pocket_name2idx = {
            str(item["pocket_name"]): index for index, item in enumerate(pocket_dataset)
        }

        def collate_pocket_net_inputs(samples):
            """Pad only model tensors; candidate key strings may have unequal lengths."""
            singleton_inputs = [
                pocket_dataset.collater([sample])["net_input"] for sample in samples
            ]
            max_len = max(item["pocket_src_tokens"].size(1) for item in singleton_inputs)
            count = len(singleton_inputs)
            device = singleton_inputs[0]["pocket_src_tokens"].device
            tokens = torch.full(
                (count, max_len),
                self.pocket_dictionary.pad(),
                dtype=singleton_inputs[0]["pocket_src_tokens"].dtype,
                device=device,
            )
            distances = torch.zeros(
                (count, max_len, max_len),
                dtype=singleton_inputs[0]["pocket_src_distance"].dtype,
                device=device,
            )
            edge_types = torch.zeros(
                (count, max_len, max_len),
                dtype=singleton_inputs[0]["pocket_src_edge_type"].dtype,
                device=device,
            )
            for index, item in enumerate(singleton_inputs):
                length = item["pocket_src_tokens"].size(1)
                tokens[index, :length] = item["pocket_src_tokens"][0]
                distances[index, :length, :length] = item["pocket_src_distance"][0]
                edge_types[index, :length, :length] = item["pocket_src_edge_type"][0]
            return {
                "pocket_src_tokens": tokens,
                "pocket_src_distance": distances,
                "pocket_src_edge_type": edge_types,
            }

        bag_reps = {}
        sequence_reps = {}
        bag_metadata = {}
        for row in tqdm(
            queries.itertuples(index=False),
            total=len(queries),
            desc="P3 candidate-pocket bags and sequences",
        ):
            uniprot = str(row.uniprot)
            ranked = sorted(
                ranked_candidates.get(uniprot, []),
                key=lambda value: (value[0], value[1]),
            )[: self.args.p3_max_pockets]
            if not ranked:
                raise KeyError(f"No P3 candidate pockets for {uniprot}")
            keys = [key for _, key in ranked]
            missing = [key for key in keys if key not in pocket_name2idx]
            if missing:
                raise KeyError(f"P3 candidate keys missing from LMDB: {missing}")
            samples = [pocket_dataset[pocket_name2idx[key]] for key in keys]
            pocket_net_input = collate_pocket_net_inputs(samples)
            pocket_net_input = unicore.utils.move_to_cuda(pocket_net_input)
            bag_sizes = torch.tensor(
                [len(keys)],
                device=pocket_net_input["pocket_src_tokens"].device,
                dtype=torch.long,
            )
            if ligand_score_aggregation:
                pocket_rep = (
                    model.pocket_set_features_forward(
                        **pocket_net_input,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
            else:
                pocket_rep = (
                    model.pocket_set_forward(
                        **pocket_net_input,
                        pocket_bag_sizes=bag_sizes,
                    )
                    .detach()
                    .cpu()
                    .numpy()[0]
                )
            bag_reps[row.target_case_id] = pocket_rep.astype(np.float32, copy=False)
            if use_protein:
                sequence = str(row.model_input_sequence)
                if not sequence or len(sequence) > 510:
                    raise ValueError(
                        f"Invalid P3 model sequence length for {row.target_case_id}: {len(sequence)}"
                    )
                sequence_rep = (
                    model.protein_forward(protein_sequences=[sequence]).detach().cpu().numpy()[0]
                )
                sequence_reps[row.target_case_id] = sequence_rep.astype(np.float32, copy=False)
            bag_metadata[row.target_case_id] = {
                "uniprot": uniprot,
                "pocket_count": len(keys),
                "candidate_pocket_keys": keys,
            }

        output_root = Path(self.args.results_path)
        output_root.mkdir(parents=True, exist_ok=True)
        run_rows = []
        for row in queries.itertuples(index=False):
            panel = ligands[ligands.target_case_id == row.target_case_id].sort_values("panel_index")
            reps, ligand_ids, labels = self._allovsbench_encode_panel(
                model,
                str(package_root),
                row.panel_lmdb_relative_path,
            )
            loader_ids = ligand_ids.astype(str)
            panel = panel.assign(ligand_id=panel.ligand_id.astype(str))
            panel_by_id = panel.set_index("ligand_id", drop=False)
            missing = set(loader_ids) - set(panel_by_id.index)
            extra = set(panel_by_id.index) - set(loader_ids)
            if len(reps) != len(panel) or missing or extra:
                raise ValueError(
                    f"P3 ligand identity mismatch for {row.target_case_id}: "
                    f"missing={len(missing)}, extra={len(extra)}"
                )
            panel = panel_by_id.loc[loader_ids].reset_index(drop=True)
            if not np.array_equal(labels, panel.label.to_numpy(dtype=np.int32)):
                raise ValueError(f"P3 label mismatch for {row.target_case_id}")
            pocket_scale, sequence_scale = model.p3_fusion_scales()
            pocket_scale = float(pocket_scale.detach().cpu())
            sequence_scale = float(sequence_scale.detach().cpu())
            if ligand_score_aggregation:
                pocket_features = torch.as_tensor(
                    bag_reps[row.target_case_id], device=model.curv.device
                )
                score_chunks = []
                for start in range(0, len(reps), 8192):
                    ligand_chunk = torch.as_tensor(
                        reps[start : start + 8192], device=model.curv.device
                    )
                    score_chunks.append(
                        model.score_pocket_ligands(pocket_features, ligand_chunk)
                        .detach()
                        .float()
                        .cpu()
                        .numpy()
                    )
                pocket_scores = pocket_scale * np.concatenate(score_chunks)
            else:
                pocket_scores = pocket_scale * (reps @ bag_reps[row.target_case_id])
            if use_protein:
                protein_scores = sequence_scale * (reps @ sequence_reps[row.target_case_id])
            else:
                protein_scores = np.zeros_like(pocket_scores)
            scores = (
                self.args.alpha_poc * pocket_scores + self.args.alpha_prot * protein_scores
            ).astype(np.float32, copy=False)
            prediction = panel[
                ["target_case_id", "uniprot", "ligand_id", "label", "hit_subtype"]
            ].copy()
            prediction["pocket_score"] = pocket_scores.astype(np.float32, copy=False)
            prediction["protein_score"] = protein_scores.astype(np.float32, copy=False)
            prediction["score"] = scores
            prediction.to_parquet(output_root / f"{row.target_case_id}.parquet", index=False)
            run_rows.append(
                {
                    "target_case_id": row.target_case_id,
                    "pocket_count": bag_metadata[row.target_case_id]["pocket_count"],
                    "score_min": float(scores.min()),
                    "score_max": float(scores.max()),
                    "score_finite": bool(np.isfinite(scores).all()),
                }
            )
            print(
                f"P3 complete: {row.target_case_id}",
                flush=True,
            )

        metadata = {
            "status": "PASS",
            "paradigm": (
                "P3_candidate_pocket_set_plus_sequence_plus_ligand"
                if use_protein
                else "P3_candidate_pocket_set_plus_ligand"
            ),
            "checkpoint_path": self.args.path,
            "candidate_lmdb": str(candidate_path),
            "candidate_truth_fields_used": False,
            "max_pockets": self.args.p3_max_pockets,
            "aggregation": (
                "complete_pocket_ligand_scores_then_cs_ippp_entmax_weighted_scalar_sum"
                if ligand_score_aggregation
                else f"shared_pocket_encoder_then_euclidean_{self.args.p3_pooling}_pooling_then_residual_mlp"
            ),
            "alpha_poc": self.args.alpha_poc,
            "alpha_prot": self.args.alpha_prot,
            "sequence_encoder_called": use_protein,
            "scoring_rule": (
                (
                    "alpha_poc_times_ligand_conditioned_score_aggregation_plus_alpha_prot_times_sequence_ligand_dot"
                    if ligand_score_aggregation
                    else "alpha_poc_times_pooled_pocket_ligand_dot_plus_alpha_prot_times_sequence_ligand_dot"
                )
                if use_protein
                else (
                    "alpha_poc_times_ligand_conditioned_score_aggregation_no_sequence_term"
                    if ligand_score_aggregation
                    else "alpha_poc_times_pooled_pocket_ligand_dot_no_sequence_term"
                )
            ),
            "ligand_conditioned": ligand_score_aggregation,
            "site_teacher_used": False,
            "targets": run_rows,
            "candidate_bags": bag_metadata,
        }
        if self.args.p3_pooling == "adaptive_max_mean":
            metadata["adaptive_max_mean"] = {
                "formula": "lambda * feature_max + (1 - lambda) * feature_mean",
                "lambda_constraint": "sigmoid",
                "lambda_initial": self.args.p3_max_mean_lambda_init,
                "lambda_learned": float(model.p3_max_mean_lambda().detach().float().cpu().item()),
                "lambda_learnable": True,
                "lambda_parameter": "p3_max_mean_lambda_logit",
            }
        with open(output_root / "run_metadata.json", "w") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)
            handle.write("\n")
        return metadata
