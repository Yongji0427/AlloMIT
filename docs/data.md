# AlloVSBench data and evaluation

Download the complete [training and test archives](../README.md#downloads) and extract them from the repository root. Each archive contains model inputs and supporting tables. The text files below list the UniProt accessions.

| Split | Targets | Download |
| --- | ---: | --- |
| Training | [27](../data/train.txt) | [train.tar.gz](https://github.com/Yongji0427/AlloMIT/releases/download/v1.0.0/train.tar.gz) |
| Test | [19](../data/test.txt) | [test.tar.gz](https://github.com/Yongji0427/AlloMIT/releases/download/v1.0.0/test.tar.gz) |

The splits share no UniProt accessions. Molecules and scaffolds may overlap. See [data sources and licenses](sources.md) and the [ASD download terms](https://mdl.shsmu.edu.cn/ASD/module/download/download.jsp?tabIndex=1).

All paths below are relative to `data/`.

## Training files

- `model_inputs/train/labels.json` and `tables/train/activity.parquet` share the UniProt accession, assay ID and ASD modulator ID.
- `model_inputs/train/ligands.lmdb` uses `smi` for the compound ID and `canonical_smiles` for the molecular string. Iterate with an LMDB cursor because numeric keys may have gaps.
- `model_inputs/train/candidates.lmdb` and `tables/candidates/train.csv` share pocket keys. Sort by `fpocket_rank` within each target.
- Keep `candidates.crop_indices.json` and `sampling.json` in `model_inputs/train/`. Both stages use the original cursor positions when sampling pockets with more than 510 atoms.

## Test files

- `model_inputs/test/manifests/queries.parquet` and `ligands.parquet` describe the targets and ligands. Panel paths are relative to `model_inputs/test/`.
- `model_inputs/test/panels/` contains one ligand LMDB per target. Join predictions to `tables/test/relations.parquet` by target case ID and ligand ID. LMDB cursor order is lexicographic.
- `model_inputs/test/candidates.lmdb` and `tables/candidates/test.csv` define the ranked candidate pockets.

## Evaluation

Overall evaluation treats both allosteric and orthosteric hits as positives. Each subtype evaluation includes only hits of that subtype and all negatives.

The [evaluator](../scripts/evaluate.py) ranks ligands by the saved `score`, which sums the pocket and sequence scores in the released configuration. BEDROC uses α = 80.5. Enrichment factors use the top 0.5%, 1% and 5% of each panel, rounding counts up. Ties retain prediction order for BEDROC and enrichment. AUROC uses average ranks for ties. Each target has equal weight in the final averages.

Use [screening and evaluation](../README.md#screen-the-test-set) to compute metrics from labeled predictions.
