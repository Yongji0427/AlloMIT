"""Training pair sampling and candidate-pocket bag construction.

AlloMIT uses MultiPocketPairDataset: ligands and labels are sampled according to
the protein-aware protocol; candidate bags are ranked and truncated independently.
Protein sequences come from the label records, not an online sequence lookup.
"""

import json
import os.path

import math
import random
from collections import defaultdict
from functools import lru_cache

import torch
from unicore.data import UnicoreDataset
import numpy as np
from . import data_utils
import rdkit
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator
from multiprocessing import Pool
from tqdm import tqdm


def get_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    fp_numpy = np.zeros((0,), np.int8)  # Generate target pointer to fill
    if mol is None:
        return None
    fingerprints_vect = rdFingerprintGenerator.GetCountFPs(
        [mol], fpType=rdFingerprintGenerator.MorganFP
    )[0]
    DataStructs.ConvertToNumpyArray(fingerprints_vect, fp_numpy)
    return fp_numpy


class PairDataset(UnicoreDataset):
    def __init__(
        self,
        args,
        pocket_dataset,
        mol_dataset,
        labels,
        split,
        use_cache=True,
        cache_dir=None,
        evaluation_kind=None,
    ):
        self.args = args
        self.pocket_dataset = pocket_dataset
        self.mol_dataset = mol_dataset
        self.labels = labels
        self.evaluation_kind = evaluation_kind

        # use the cached file, or it will take loooooong time to load
        if use_cache:
            pocket_name2idx_file = f"{cache_dir}/cache/pocket_name2idx_train_blend.json"
            if os.path.exists(pocket_name2idx_file):
                self.pocket_name2idx = json.load(open(pocket_name2idx_file))
            else:
                self.pocket_name2idx = {
                    x["pocket_name"]: i for i, x in enumerate(self.pocket_dataset)
                }
                json.dump(self.pocket_name2idx, open(pocket_name2idx_file, "w"))
        else:
            self.pocket_name2idx = {x["pocket_name"]: i for i, x in enumerate(self.pocket_dataset)}

        if use_cache:
            mol_smi2idx_file = f"{cache_dir}/cache/mol_smi2idx_train_blend.json"
            if os.path.exists(mol_smi2idx_file):
                self.mol_smi2idx = json.load(open(mol_smi2idx_file))
            else:
                self.mol_smi2idx = {x["smi_name"]: i for i, x in enumerate(self.mol_dataset)}
                json.dump(self.mol_smi2idx, open(mol_smi2idx_file, "w"))
        else:
            self.mol_smi2idx = {x["smi_name"]: i for i, x in enumerate(self.mol_dataset)}

        uniprot_ids = [x["uniprot"] for x in labels]
        self.uniprot_id_dict = {x: i for i, x in enumerate(set(uniprot_ids))}
        self.split = split
        if self.split == "train":
            self.max_lignum = args.max_lignum  # default=16
        else:
            self.max_lignum = args.test_max_lignum  # default 512

        if self.split == "train":
            self.sampler_type = getattr(args, "sampler_type", "legacy")
            if self.sampler_type in {"protein_aware", "source_balanced", "target_balanced"}:
                if not args.sampler_config:
                    raise ValueError(
                        "--sampler-config is required for {} sampling".format(self.sampler_type)
                    )
                with open(args.sampler_config) as handle:
                    self.sampler_config = json.load(handle)
                if self.sampler_type == "target_balanced":
                    self.trainidxmap = self._build_target_balanced_trainidxmap(0)
                elif self.sampler_type == "source_balanced":
                    self.trainidxmap = self._build_source_balanced_trainidxmap(0)
                else:
                    self.trainidxmap = self._build_protein_aware_trainidxmap(0)
            else:
                self.trainidxmap = []
                for idx, assay_item in enumerate(self.labels):
                    self.trainidxmap += [idx] * math.ceil(
                        len(assay_item["ligands"]) / max(self.max_lignum, 32)
                    )

        self.epoch = 0

    @staticmethod
    def _apportion(total, counts):
        raw = [total * count / sum(counts) for count in counts]
        quotas = [int(math.floor(value)) for value in raw]
        for index, count in enumerate(counts):
            if count >= 3 and quotas[index] < 3:
                quotas[index] = 3
        while sum(quotas) < total:
            index = max(range(len(raw)), key=lambda item: raw[item] - math.floor(raw[item]))
            quotas[index] += 1
            raw[index] = math.floor(raw[index])
        return quotas

    def _build_protein_aware_trainidxmap(self, epoch):
        config = self.sampler_config
        small = int(config["small_unique_ligand_threshold"])
        mid = int(config["mid_unique_ligand_threshold"])
        alpha = float(config["dominant_alpha"])
        max_per_chunk = min(int(config["max_ligands_per_sample"]), int(self.max_lignum))
        min_per_chunk = int(config["min_ligands_per_chunk"])
        grouped = defaultdict(list)
        for assay_idx, assay in enumerate(self.labels):
            by_key = defaultdict(list)
            for lig_idx, ligand in enumerate(assay["ligands"]):
                by_key[ligand.get("canonical_smiles") or ligand["smi"]].append(lig_idx)
            grouped[assay["uniprot"]].append((assay_idx, by_key))
        rng = random.Random(int(config["base_seed"]) + int(epoch))
        chunks = []
        for uniprot in sorted(grouped):
            assays = grouped[uniprot]
            unique_count = len(set().union(*(set(by_key) for _, by_key in assays)))
            if unique_count <= small:
                quota, replace = int(config.get("small_quota", small)), True
            elif unique_count <= mid:
                quota, replace = unique_count, False
            else:
                quota, replace = int(math.ceil(unique_count**alpha)), False
            for (assay_idx, by_key), assay_quota in zip(
                assays, self._apportion(quota, [len(x[1]) for x in assays])
            ):
                keys = sorted(by_key)
                if not keys or assay_quota < min_per_chunk:
                    continue
                selected_keys = (
                    [rng.choice(keys) for _ in range(assay_quota)]
                    if replace or assay_quota > len(keys)
                    else rng.sample(keys, assay_quota)
                )
                selected = [rng.choice(by_key[key]) for key in selected_keys]
                assay_chunks = [
                    selected[start : start + max_per_chunk]
                    for start in range(0, len(selected), max_per_chunk)
                ]
                if len(assay_chunks) > 1 and len(assay_chunks[-1]) < min_per_chunk:
                    needed = min_per_chunk - len(assay_chunks[-1])
                    assay_chunks[-1] = assay_chunks[-2][-needed:] + assay_chunks[-1]
                    assay_chunks[-2] = assay_chunks[-2][:-needed]
                chunks.extend(
                    {"assay_idx": assay_idx, "lig_idxes": indices}
                    for indices in assay_chunks
                    if len(indices) >= min_per_chunk
                )
        rng.shuffle(chunks)
        return chunks

    def _build_target_balanced_trainidxmap(self, epoch):
        """Draw the same number of ligand chunks for every training target."""
        config = self.sampler_config
        chunks_per_target = int(config["chunks_per_target"])
        ligands_per_chunk = min(int(config["ligands_per_chunk"]), int(self.max_lignum))
        if chunks_per_target <= 0 or ligands_per_chunk <= 0:
            raise ValueError("target-balanced sampler quotas must be positive")

        grouped = defaultdict(list)
        for assay_idx, assay in enumerate(self.labels):
            by_key = defaultdict(list)
            for lig_idx, ligand in enumerate(assay["ligands"]):
                key = ligand.get("canonical_smiles") or ligand["smi"]
                by_key[key].append(lig_idx)
            if by_key:
                grouped[str(assay["uniprot"])].append((assay_idx, by_key))

        rng = random.Random(int(config["base_seed"]) + int(epoch))
        chunks = []
        for uniprot in sorted(grouped):
            assays = grouped[uniprot]
            for chunk_index in range(chunks_per_target):
                assay_idx, by_key = assays[(chunk_index + int(epoch)) % len(assays)]
                keys = sorted(by_key)
                if len(keys) >= ligands_per_chunk:
                    selected_keys = rng.sample(keys, ligands_per_chunk)
                else:
                    selected_keys = [rng.choice(keys) for _ in range(ligands_per_chunk)]
                chunks.append(
                    {
                        "assay_idx": assay_idx,
                        "lig_idxes": [rng.choice(by_key[key]) for key in selected_keys],
                        "uniprot": uniprot,
                    }
                )
        rng.shuffle(chunks)
        return chunks

    @staticmethod
    def _apportion_exact(total, counts, rng):
        if total <= 0 or not counts or sum(counts) <= 0:
            return [0] * len(counts)
        raw = [total * count / sum(counts) for count in counts]
        quotas = [int(math.floor(value)) for value in raw]
        order = list(range(len(counts)))
        rng.shuffle(order)
        order.sort(key=lambda index: raw[index] - quotas[index], reverse=True)
        for index in order[: total - sum(quotas)]:
            quotas[index] += 1
        return quotas

    def _build_source_balanced_trainidxmap(self, epoch):
        """Build target-aware chunks with an exact per-target source draw ratio."""
        config = self.sampler_config
        source_field = config.get("source_field", "source_group")
        source_ratios = {str(key): int(value) for key, value in config["source_ratios"].items()}
        reference_source = str(config.get("reference_source", "allosteric"))
        if reference_source not in source_ratios:
            raise ValueError("reference_source must be present in source_ratios")
        if any(value <= 0 for value in source_ratios.values()):
            raise ValueError("source ratios must be positive integers")

        small = int(config["small_unique_ligand_threshold"])
        mid = int(config["mid_unique_ligand_threshold"])
        alpha = float(config["dominant_alpha"])
        max_per_chunk = min(int(config["max_ligands_per_sample"]), int(self.max_lignum))
        min_per_chunk = int(config.get("min_ligands_per_chunk", 1))
        if min_per_chunk != 1:
            raise ValueError("source_balanced sampling requires min_ligands_per_chunk=1")

        grouped = defaultdict(lambda: defaultdict(list))
        for assay_idx, assay in enumerate(self.labels):
            source = assay.get(source_field)
            if source not in source_ratios:
                raise ValueError(
                    "assay {} has invalid {}={!r}".format(
                        assay.get("assay_id", assay_idx), source_field, source
                    )
                )
            by_key = defaultdict(list)
            for lig_idx, ligand in enumerate(assay["ligands"]):
                key = ligand.get("canonical_smiles") or ligand["smi"]
                by_key[key].append(lig_idx)
            if by_key:
                grouped[str(assay["uniprot"])][str(source)].append((assay_idx, by_key))

        rng = random.Random(int(config["base_seed"]) + int(epoch))
        chunks = []
        for uniprot in sorted(grouped):
            source_assays = grouped[uniprot]
            missing_sources = set(source_ratios) - set(source_assays)
            if missing_sources:
                raise ValueError(
                    "target {} lacks required sources {}".format(uniprot, sorted(missing_sources))
                )
            reference_assays = source_assays[reference_source]
            reference_count = len(set().union(*(set(by_key) for _, by_key in reference_assays)))
            if reference_count <= small:
                reference_quota = int(config.get("small_quota", small))
            elif reference_count <= mid:
                reference_quota = reference_count
            else:
                reference_quota = int(math.ceil(reference_count**alpha))

            reference_ratio = source_ratios[reference_source]
            for source in sorted(source_ratios):
                numerator = reference_quota * source_ratios[source]
                if numerator % reference_ratio:
                    raise ValueError(
                        "source ratio does not yield an integral quota for {}".format(source)
                    )
                source_quota = numerator // reference_ratio
                assays = source_assays[source]
                assay_quotas = self._apportion_exact(
                    source_quota, [len(by_key) for _, by_key in assays], rng
                )
                for (assay_idx, by_key), assay_quota in zip(assays, assay_quotas):
                    if assay_quota <= 0:
                        continue
                    keys = sorted(by_key)
                    selected_keys = (
                        [rng.choice(keys) for _ in range(assay_quota)]
                        if assay_quota > len(keys)
                        else rng.sample(keys, assay_quota)
                    )
                    selected = [rng.choice(by_key[key]) for key in selected_keys]
                    for start in range(0, len(selected), max_per_chunk):
                        indices = selected[start : start + max_per_chunk]
                        chunks.append(
                            {
                                "assay_idx": assay_idx,
                                "lig_idxes": indices,
                                "source_group": source,
                                "uniprot": uniprot,
                            }
                        )
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        batch_divisor = int(self.args.batch_size) * world_size
        remainder = len(chunks) % batch_divisor
        if remainder:
            ratio_sum = sum(source_ratios.values())
            padding_units = next(
                (
                    units
                    for units in range(1, batch_divisor + 1)
                    if (len(chunks) + units * ratio_sum) % batch_divisor == 0
                ),
                None,
            )
            if padding_units is None:
                raise ValueError(
                    "cannot pad source_balanced chunks to batch/world divisor "
                    "without breaking the source ratio"
                )
            padding_uniprot = sorted(grouped)[0]
            padding_sources = grouped[padding_uniprot]
            for source in sorted(source_ratios):
                assay_idx, by_key = padding_sources[source][0]
                keys = sorted(by_key)
                for _ in range(padding_units * source_ratios[source]):
                    key = rng.choice(keys)
                    chunks.append(
                        {
                            "assay_idx": assay_idx,
                            "lig_idxes": [rng.choice(by_key[key])],
                            "source_group": source,
                            "uniprot": padding_uniprot,
                            "batch_divisibility_padding": True,
                        }
                    )
        rng.shuffle(chunks)
        return chunks

    def __len__(self):
        if self.split == "train":
            import os

            world_size = int(os.environ.get("WORLD_SIZE", "1"))
            div = self.args.batch_size * world_size
            return (len(self.trainidxmap) // div) * div
        else:
            return len(self.labels)

    def set_epoch(self, epoch):
        self.epoch = epoch
        if self.split == "train":
            if self.sampler_type == "target_balanced":
                self.trainidxmap = self._build_target_balanced_trainidxmap(epoch)
            elif self.sampler_type == "protein_aware":
                self.trainidxmap = self._build_protein_aware_trainidxmap(epoch)
            elif self.sampler_type == "source_balanced":
                self.trainidxmap = self._build_source_balanced_trainidxmap(epoch)
        self.pocket_dataset.set_epoch(epoch)
        self.mol_dataset.set_epoch(epoch)
        super().set_epoch(epoch)

    def collater(self, samples):
        ret_pocket = []
        ret_lig = []
        batch_list = []
        act_list = []
        uniprot_list = []
        lig_uniprot_list = []
        uniprot_name_list = []
        lig_uniprot_name_list = []
        ligand_key_list = []
        ret_protein = []
        assay_id_list = []

        if len(samples) == 0:
            return {}
        for pocket, ligs, acts, uniprot, assay_id, prot_seq, ligand_keys in samples:
            ret_pocket.append(pocket)
            lignum_old = len(ret_lig)
            ret_lig += ligs
            batch_list.append([lignum_old, len(ret_lig)])
            uniprot_id = self.uniprot_id_dict[uniprot]
            uniprot_list.append(uniprot_id)
            lig_uniprot_list.extend([uniprot_id] * len(ligs))
            uniprot_name_list.append(str(uniprot))
            lig_uniprot_name_list.extend([str(uniprot)] * len(ligs))
            ligand_key_list.extend(ligand_keys)
            assay_id_list.append(assay_id)
            act_list.append(acts)
            ret_protein.append(prot_seq)

        ret_pocket = self.pocket_dataset.collater(ret_pocket)
        ret_lig = self.mol_dataset.collater(ret_lig)
        return {
            "pocket": ret_pocket,
            "lig": ret_lig,
            "protein": ret_protein,
            "batch_list": batch_list,
            "act_list": act_list,
            "uniprot_list": uniprot_list,
            "lig_uniprot_list": lig_uniprot_list,
            "uniprot_name_list": uniprot_name_list,
            "lig_uniprot_name_list": lig_uniprot_name_list,
            "ligand_key_list": ligand_key_list,
            "assay_id_list": assay_id_list,
            "evaluation_kind": self.evaluation_kind,
        }

    # @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        if self.split == "train":
            index_item = self.trainidxmap[idx]
            if isinstance(index_item, dict):
                t_idx = index_item["assay_idx"]
                selected_lig_idxes = index_item["lig_idxes"]
            else:
                t_idx = index_item
                selected_lig_idxes = None
        else:
            t_idx = idx
            selected_lig_idxes = None

        with data_utils.numpy_seed(1111, idx, self.epoch):
            pocket_name = np.random.choice(self.labels[t_idx]["pockets"], 1, replace=False)[0]

        lig_info = self.labels[t_idx]["ligands"]
        lig_info = [x for x in lig_info if x["smi"] in self.mol_smi2idx]
        if selected_lig_idxes is not None:
            lig_info = [lig_info[index] for index in selected_lig_idxes]
        uniprot = self.labels[t_idx]["uniprot"]
        assay_id = self.labels[t_idx].get("assay_id", "none")
        prot_seq = self.labels[t_idx]["sequence"]
        if selected_lig_idxes is None and len(lig_info) > self.max_lignum:
            with data_utils.numpy_seed(1111, idx, self.epoch):
                lig_idxes = np.random.choice(
                    list(range(len(lig_info))), self.max_lignum, replace=False
                )
                lig_idxes = sorted(lig_idxes)
                lig_info = [lig_info[idx] for idx in lig_idxes]

        lig_idxes = [self.mol_smi2idx[info["smi"]] for info in lig_info]
        ligand_keys = [info.get("canonical_smiles") or info["smi"] for info in lig_info]
        pocket_idx = self.pocket_name2idx[pocket_name]
        lig_act = [info["act"] for info in lig_info]
        pocket_data = self.pocket_dataset[pocket_idx]
        lig_data = [self.mol_dataset[x] for x in lig_idxes]

        return pocket_data, lig_data, lig_act, uniprot, assay_id, prot_seq, ligand_keys


class MultiPocketPairDataset(PairDataset):
    """P3 dataset: one ligand assay is paired with a fixed candidate-pocket bag."""

    def __init__(
        self,
        args,
        pocket_dataset,
        mol_dataset,
        labels,
        split,
        candidate_keys_by_uniprot,
        use_cache=False,
        cache_dir=None,
        evaluation_kind=None,
    ):
        super().__init__(
            args,
            pocket_dataset,
            mol_dataset,
            labels,
            split,
            use_cache=use_cache,
            cache_dir=cache_dir,
            evaluation_kind=evaluation_kind,
        )
        self.candidate_keys_by_uniprot = {
            str(uniprot): list(keys) for uniprot, keys in candidate_keys_by_uniprot.items()
        }
        missing_targets = sorted(
            {str(item["uniprot"]) for item in labels} - set(self.candidate_keys_by_uniprot)
        )
        if missing_targets:
            raise ValueError("P3 candidate pockets are missing targets: {}".format(missing_targets))
        missing_keys = sorted(
            {
                key
                for keys in self.candidate_keys_by_uniprot.values()
                for key in keys
                if key not in self.pocket_name2idx
            }
        )
        if missing_keys:
            raise ValueError(
                "P3 candidate pocket keys are absent from LMDB: {}".format(missing_keys[:10])
            )

    def collater(self, samples):
        ret_pockets = []
        pocket_bag_sizes = []
        pocket_key_bags = []
        ret_lig = []
        batch_list = []
        act_list = []
        uniprot_list = []
        lig_uniprot_list = []
        uniprot_name_list = []
        lig_uniprot_name_list = []
        ligand_key_list = []
        ret_protein = []
        assay_id_list = []

        if len(samples) == 0:
            return {}
        for pockets, pocket_keys, ligs, acts, uniprot, assay_id, prot_seq, ligand_keys in samples:
            if not pockets:
                raise ValueError("P3 pocket bag cannot be empty")
            ret_pockets.extend(pockets)
            pocket_bag_sizes.append(len(pockets))
            pocket_key_bags.append(pocket_keys)
            lignum_old = len(ret_lig)
            ret_lig += ligs
            batch_list.append([lignum_old, len(ret_lig)])
            uniprot_id = self.uniprot_id_dict[uniprot]
            uniprot_list.append(uniprot_id)
            lig_uniprot_list.extend([uniprot_id] * len(ligs))
            uniprot_name_list.append(str(uniprot))
            lig_uniprot_name_list.extend([str(uniprot)] * len(ligs))
            ligand_key_list.extend(ligand_keys)
            assay_id_list.append(assay_id)
            act_list.append(acts)
            ret_protein.append(prot_seq)

        pocket_net_input = {}
        for key, dataset in self.pocket_dataset.defn.items():
            if not key.startswith("net_input."):
                continue
            pocket_net_input[key.split(".", 1)[1]] = dataset.collater(
                [sample[key] for sample in ret_pockets]
            )
        ret_pocket = {"net_input": pocket_net_input}
        ret_pocket["net_input"]["pocket_bag_sizes"] = torch.tensor(
            pocket_bag_sizes, dtype=torch.long
        )
        ret_lig = self.mol_dataset.collater(ret_lig)
        return {
            "pocket": ret_pocket,
            "lig": ret_lig,
            "protein": ret_protein,
            "batch_list": batch_list,
            "act_list": act_list,
            "uniprot_list": uniprot_list,
            "lig_uniprot_list": lig_uniprot_list,
            "uniprot_name_list": uniprot_name_list,
            "lig_uniprot_name_list": lig_uniprot_name_list,
            "ligand_key_list": ligand_key_list,
            "assay_id_list": assay_id_list,
            "pocket_key_bags": pocket_key_bags,
            "evaluation_kind": self.evaluation_kind,
        }

    def __getitem__(self, idx):
        if self.split == "train":
            index_item = self.trainidxmap[idx]
            if isinstance(index_item, dict):
                t_idx = index_item["assay_idx"]
                selected_lig_idxes = index_item["lig_idxes"]
            else:
                t_idx = index_item
                selected_lig_idxes = None
        else:
            t_idx = idx
            selected_lig_idxes = None

        lig_info = self.labels[t_idx]["ligands"]
        lig_info = [x for x in lig_info if x["smi"] in self.mol_smi2idx]
        if selected_lig_idxes is not None:
            lig_info = [lig_info[index] for index in selected_lig_idxes]
        uniprot = str(self.labels[t_idx]["uniprot"])
        assay_id = self.labels[t_idx].get("assay_id", "none")
        prot_seq = self.labels[t_idx]["sequence"]
        if selected_lig_idxes is None and len(lig_info) > self.max_lignum:
            with data_utils.numpy_seed(1111, idx, self.epoch):
                lig_idxes = np.random.choice(
                    list(range(len(lig_info))), self.max_lignum, replace=False
                )
                lig_info = [lig_info[index] for index in sorted(lig_idxes)]

        lig_idxes = [self.mol_smi2idx[info["smi"]] for info in lig_info]
        ligand_keys = [info.get("canonical_smiles") or info["smi"] for info in lig_info]
        pocket_keys = self.candidate_keys_by_uniprot[uniprot]
        pocket_data = [self.pocket_dataset[self.pocket_name2idx[key]] for key in pocket_keys]
        lig_data = [self.mol_dataset[index] for index in lig_idxes]
        lig_act = [info["act"] for info in lig_info]
        return (
            pocket_data,
            pocket_keys,
            lig_data,
            lig_act,
            uniprot,
            assay_id,
            prot_seq,
            ligand_keys,
        )
