# AlloMIT

**Boosting Allosteric Virtual Screening via Multi-Instance Parameter-Efficient Tuning**

AlloMIT ranks ligands for proteins with unknown allosteric sites. It learns from target–ligand activity measurements without requiring pocket-level labels. This repository implements AlloMIT on [HypSeek](https://github.com/jianhuiwemi/HypSeek) and provides the [AlloVSBench training and test sets](#downloads), model checkpoints and evaluation code.

On AlloVSBench, AlloMIT improved early enrichment of allosteric hits while maintaining overall screening performance. These results suggest that AlloMIT can help prioritize compounds for experimental testing in the search for new allosteric hits.

[Downloads](#downloads) · [Run screening](#screen-the-test-set) · [Train AlloMIT](#train-allomit) · [Evaluation protocol](docs/data.md#evaluation)

## How AlloMIT works

[![AlloMIT architecture and Contextual Sparse Pocket Aggregation](assets/overview.png)](assets/overview.png)

For each target, AlloMIT treats up to 30 candidate pockets detected by fpocket as a single **bag of instances**. Different ligands can favor different pockets on the same protein.

1. **Score each pocket.** A shared residual MLP adjusts the pretrained pocket representations. The model then scores each pocket against the query ligand.
2. **Aggregate the scores.** Contextual Sparse Pocket Aggregation (CSPA) uses each pocket’s structural context within the bag and its compatibility with the ligand to assign sparse weights. Pockets with zero weight contribute nothing to that ligand’s score.
3. **Rank the library.** AlloMIT adds the weighted pocket score to the protein sequence–ligand score and ranks ligands by the sum, highest first.

Training proceeds in [two stages](#train-allomit). First, AlloMIT learns to calibrate and aggregate pocket scores with the pretrained encoders frozen. It then freezes the residual MLP and CSPA and tunes selected encoder parameters.

## Downloads

```bash
git clone https://github.com/Yongji0427/AlloMIT.git
cd AlloMIT
```

Download the files for your workflow from [release v1.0.0](https://github.com/Yongji0427/AlloMIT/releases/tag/v1.0.0) and save them in the repository root.

| Workflow | Files required |
| --- | --- |
| Screen the test set and evaluate predictions | [AlloMIT checkpoint](https://github.com/Yongji0427/AlloMIT/releases/download/v1.0.0/AlloMIT-weights.tar.gz), [ESM2 cache](https://github.com/Yongji0427/AlloMIT/releases/download/v1.0.0/ESM2-cache.tar.gz), [test set](https://github.com/Yongji0427/AlloMIT/releases/download/v1.0.0/test.tar.gz) |
| Train both stages and evaluate the new model | [HypSeek initialization](https://github.com/Yongji0427/AlloMIT/releases/download/v1.0.0/HypSeek-weights.tar.gz), [ESM2 cache](https://github.com/Yongji0427/AlloMIT/releases/download/v1.0.0/ESM2-cache.tar.gz), [training set](https://github.com/Yongji0427/AlloMIT/releases/download/v1.0.0/train.tar.gz), [test set](https://github.com/Yongji0427/AlloMIT/releases/download/v1.0.0/test.tar.gz) |

See the [AlloVSBench data guide](docs/data.md) for the archive layout, target lists and evaluation protocol.

## GPU setup

We used Linux, Python 3.11, PyTorch 2.7.0 and CUDA 11.8. Follow the [GPU installation instructions](docs/running.md#gpu-environment) to create the environment and install the patched Uni-Core version.

Run all commands below from the repository root. Both workflows use the ESM2 cache and the test split. The configuration script checks for the test inputs even when configuring training.

```bash
conda activate allomit
tar -xzf ESM2-cache.tar.gz
tar -xzf test.tar.gz
export HF_HOME="$PWD/weights/huggingface"
```

Set `HF_HOME` again in each new shell. Use fresh configuration filenames and output directories for repeat runs. Omit `--execute` from a [launcher](scripts/run.py) command to inspect the resolved command before running it.

### Screen the test set

The [inference configuration](configs/infer.json) uses `P3_MULTI_POCKET` to rank ligands for each test target with the released AlloMIT checkpoint.

```bash
tar -xzf AlloMIT-weights.tar.gz
python scripts/configure.py --output configs/assets.local.json
python scripts/run.py infer --assets configs/assets.local.json \
  --checkpoint "$PWD/weights/allomit.pt" --output outputs/inference --execute
python scripts/evaluate.py --predictions outputs/inference/predictions \
  --output outputs/inference/metrics
```

The [screening pipeline](src/stage2/unimol/tasks/test_task.py) writes one Parquet file per target under `outputs/inference/predictions/`. Each row includes the ligand ID, label, `pocket_score`, `protein_score` and the combined `score` used for ranking.

The [evaluator](scripts/evaluate.py) writes `per_target_metrics.csv`, `summary.csv` and `verification.json` under `outputs/inference/metrics/`.

### Train AlloMIT

| Stage | Starting point | Trainable parameters |
| --- | --- | --- |
| [1. Warm-up](src/stage1/unimol/tasks/train_task.py) ([config](configs/stage1.json)) | [CASF-selected HypSeek checkpoint](docs/sources.md) | Residual pocket MLP and [CSPA](src/stage1/unimol/models/cspa.py) |
| [2. Joint tuning](src/stage2/unimol/tasks/train_task.py) ([config](configs/stage2.json)) | Selected Stage 1 checkpoint | Adapters in the last two ligand encoder layers and LayerNorm parameters in the pocket and sequence encoders |

Stage 2 freezes both Stage 1 modules and uses learning rates of `1e-4` for ligand adapters and `5e-6` for LayerNorm parameters. The checkpoint key `cs_ippp` refers to CSPA.

Each stage runs for 20 epochs. The [selection script](scripts/select_checkpoint.py) chooses the lowest epoch-end training loss, breaking ties in favor of the earlier epoch. The reference run selected epoch 15 in both stages.

```bash
tar -xzf train.tar.gz
tar -xzf HypSeek-weights.tar.gz
python scripts/configure.py --training \
  --hypseek-checkpoint "$PWD/weights/hypseek.pt" --output configs/training.local.json

python scripts/run.py stage1 --assets configs/training.local.json \
  --output outputs/stage1 --execute
python scripts/select_checkpoint.py outputs/stage1

STAGE1_CHECKPOINT=$(python -c 'import json; print(json.load(open("outputs/stage1/selection.json"))["checkpoint"])')
python scripts/run.py stage2 --assets configs/training.local.json \
  --checkpoint "$STAGE1_CHECKPOINT" --output outputs/stage2 --execute
python scripts/select_checkpoint.py outputs/stage2
```

To evaluate your own checkpoint, use the selected Stage 2 model and a new output directory.

```bash
STAGE2_CHECKPOINT=$(python -c 'import json; print(json.load(open("outputs/stage2/selection.json"))["checkpoint"])')
python scripts/run.py infer --assets configs/training.local.json \
  --checkpoint "$STAGE2_CHECKPOINT" --output outputs/retrained --execute
python scripts/evaluate.py --predictions outputs/retrained/predictions \
  --output outputs/retrained/metrics
```

See the [run guide](docs/running.md) for details on numerical variation between runs.

## Citation and acknowledgments

If you use AlloMIT or AlloVSBench, please cite *Boosting Allosteric Virtual Screening via Multi-Instance Parameter-Efficient Tuning* and report the software version. Citation metadata is available in [CITATION.cff](CITATION.cff).

AlloMIT builds on HypSeek, Uni-Mol, Uni-Core and ESM2. See [Sources and attribution](docs/sources.md) for upstream repositories, model provenance, datasets and licenses.
