#!/usr/bin/env python3
"""Run the fixed Stage 1, Stage 2, or screening configuration.

The JSON templates contain the recorded hyperparameters.
The default prints the resolved command without creating or executing anything.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parents[1]

# Each stage registers its own Uni-Core task. Screening uses the Stage 2 loader.
SOURCE_STAGE = {"stage1": "stage1", "stage2": "stage2", "infer": "stage2"}


def parse_arguments():
    """Parse and validate options that do not require reading assets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=SOURCE_STAGE,
        help="stage1: train the pocket head, stage2: tune the encoders, infer: screen test targets",
    )
    parser.add_argument(
        "--assets", type=Path, required=True, help="JSON mapping asset names to absolute paths"
    )
    parser.add_argument("--output", type=Path, required=True, help="new or empty output directory")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Stage 1 checkpoint for stage2, or trained checkpoint for infer",
    )
    parser.add_argument("--master-port", type=int, default=19967)
    parser.add_argument("--execute", action="store_true", help="run the command")
    args = parser.parse_args()
    if args.mode in ("stage2", "infer") and args.checkpoint is None:
        parser.error("--checkpoint is required for stage2 and infer")
    if not 1024 <= args.master_port <= 65535:
        parser.error("--master-port must be between 1024 and 65535")
    return parser, args


def resolve_command(parser, args):
    """Resolve asset and output paths into the recorded command template."""
    try:
        assets = json.loads(args.assets.expanduser().read_text())
    except (OSError, json.JSONDecodeError) as error:
        parser.error(f"Cannot read the asset configuration: {error}")
    if not isinstance(assets, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in assets.items()
    ):
        parser.error("assets must be a JSON object of string paths")
    if args.mode == "stage1" and not assets.get("hypseek_checkpoint"):
        parser.error("Stage 1 needs --hypseek-checkpoint in scripts/configure.py")
    output = args.output.expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--output must be a new or empty directory")
    values = dict(assets)
    values.update(
        package=str(PACKAGE),
        output=str(output),
        predictions=str(output / "predictions"),
        checkpoints=str(output / "checkpoints"),
        audit=str(output / "audits" / "parameter_audit.json"),
        checkpoint=str(args.checkpoint.expanduser().resolve()) if args.checkpoint else "",
        master_port=str(args.master_port),
    )
    template = json.loads((PACKAGE / "configs" / (args.mode + ".json")).read_text())
    try:
        command = [token.format_map(values) for token in template]
    except KeyError as exc:
        parser.error("missing asset: " + str(exc))
    return values, command, output


def verify_inputs(parser, args, values):
    """Check required input paths and return the source directory."""
    files = ["python"]
    if args.mode == "infer":
        files += ["test_candidates", "checkpoint"]
        folder = "test_data"
    else:
        files += ["unicore_train", "train_labels", "sampler", "train_candidates"]
        files.append("hypseek_checkpoint" if args.mode == "stage1" else "checkpoint")
        folder = "train_data"

    for name in [folder, *files]:
        path = Path(values.get(name, ""))
        exists = path.is_dir() if name == folder else path.is_file()
        if not path.is_absolute() or not exists:
            parser.error(f"Expected an existing absolute path for {name}: {path}")

    # These files are opened by the loaders relative to a directory or LMDB.
    # Validate the paths the code will use, even for hand-written asset JSON.
    data = Path(values[folder])
    if args.mode == "infer":
        inputs = [data / "manifests" / f"{name}.parquet" for name in ("queries", "ligands")]
    else:
        indices = Path(values["train_candidates"]).with_suffix(".crop_indices.json")
        inputs = [data / "ligands.lmdb", indices]
    for path in inputs:
        if not path.is_file():
            parser.error(f"Missing {args.mode} input: {path}")

    code_dir = PACKAGE / "src" / SOURCE_STAGE[args.mode]
    if not (code_dir / "unimol" / "test.py").is_file():
        parser.error("package code is missing")
    if values.get("hf_home"):
        hf_home = Path(values["hf_home"]).expanduser()
        if not hf_home.is_absolute() or not hf_home.is_dir():
            parser.error("hf_home must be an existing absolute directory: {}".format(hf_home))
    return code_dir


def build_environment(code_dir, hf_home=None):
    """Recreate the recorded offline inference/training environment."""
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="0",
        OMP_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        TORCH_NCCL_ASYNC_ERROR_HANDLING="1",
    )
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(code_dir), str(code_dir / "unimol"), env.get("PYTHONPATH", "")])
    )
    if hf_home:
        env["HF_HOME"] = str(Path(hf_home).expanduser())
    return env


def main():
    parser, args = parse_arguments()
    values, command, output = resolve_command(parser, args)
    print(shlex.join(command), flush=True)
    if not args.execute:
        return
    code_dir = verify_inputs(parser, args, values)
    output.mkdir(parents=True, exist_ok=True)
    if args.mode != "infer":
        (output / "checkpoints").mkdir()
        (output / "audits").mkdir()
    (output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    log_path = output / ("inference.log" if args.mode == "infer" else "train.log")
    env = build_environment(code_dir, values.get("hf_home"))
    with log_path.open("w") as log:
        result = subprocess.run(
            command, cwd=code_dir, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    print("exit code:", result.returncode, "log:", log_path, flush=True)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
