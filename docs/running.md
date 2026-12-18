# Installation and run notes

Run the installation commands from the repository root.

## GPU environment

The recorded runs used Linux, Python 3.11, PyTorch 2.7.0 with CUDA 11.8 and Uni-Core. The environment file installs the Python dependencies. Install the GPU build of PyTorch separately and apply the included patch to the pinned Uni-Core source before installation. The patch skips loading validation subsets when validation is disabled.

```bash
conda env create -f environment.yml
conda activate allomit
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu118
UC_DIR=$(mktemp -d)
git clone https://github.com/dptech-corp/Uni-Core.git "$UC_DIR/Uni-Core"
git -C "$UC_DIR/Uni-Core" checkout ace6fae1c8479a9751f2bb1e1d6e4047427bc134
git -C "$UC_DIR/Uni-Core" apply "$PWD/third_party/uni-core/disable-validation.patch"
python -m pip install --no-build-isolation "$UC_DIR/Uni-Core"
export HF_HOME="$PWD/weights/huggingface"
```

## Running AlloMIT

Follow the [setup and extraction steps](../README.md#gpu-setup), then [screen the test set](../README.md#screen-the-test-set) or [train both stages](../README.md#train-allomit).

- The launcher selects CUDA device 0 and uses the offline ESM2 cache. Set `HF_HOME` in each new shell.
- The generated configuration files store absolute paths. If you move the repository, generate a new configuration with a fresh filename.
- To keep inputs outside the repository, pass `--dataset-root /path/to/data` to `scripts/configure.py`. This directory must contain `model_inputs/`.

## Comparing predictions

If you have a labeled reference run, add `--reference /path/to/predictions` to [the evaluation command](../README.md#screen-the-test-set). The evaluator checks ligand identities, row order, candidate pockets, all three scores and metrics.

Even small numerical differences produce `DIFFERENT`. Atom sampling for large pockets and changes in the runtime can affect predictions. Training runs can also sample different ligand conformers.
