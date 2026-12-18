#!/usr/bin/env python3 -u
# Copyright (c) DP Techonology, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import logging

import numpy as np
import torch
from numpy.dtypes import Float64DType
from unicore import checkpoint_utils, distributed_utils, options, tasks

torch.serialization.add_safe_globals(
    [
        argparse.Namespace,
        np.core.multiarray.scalar,
        np.dtype,
        Float64DType,
    ]
)

logger = logging.getLogger("unimol.inference")


def main(args):
    use_fp16 = args.fp16
    use_cuda = torch.cuda.is_available() and not args.cpu

    if use_cuda:
        torch.cuda.set_device(args.device_id)

    logger.info("loading model(s) from {}".format(args.path))
    state = checkpoint_utils.load_checkpoint_to_cpu(args.path)
    task = tasks.setup_task(args)
    model = task.build_model(args)
    head_path = getattr(args, "allomit_aggregation_head_state", None)
    if args.p3_pooling == "cs_ippp":
        # A parent without pooler weights is valid only with a complete head overlay.
        model.load_cs_ippp_checkpoint(state["model"], initialize_pooler=bool(head_path))
    else:
        if any(name.startswith("cs_ippp.") for name in state["model"]):
            raise ValueError("CS-IPPP checkpoint requires --p3-pooling cs_ippp")
        model.load_state_dict(state["model"], strict=False)
    if head_path:
        head_payload = torch.load(head_path, map_location="cpu", weights_only=False)
        head_state = head_payload["head_state"]
        expected = {
            "pocket_set_mlp.0.weight",
            "pocket_set_mlp.0.bias",
            "pocket_set_mlp.3.weight",
            "pocket_set_mlp.3.bias",
        }
        if args.p3_pooling == "adaptive_max_mean":
            expected.add("p3_max_mean_lambda_logit")
        if args.p3_pooling == "cs_ippp":
            expected.update(name for name in model.state_dict() if name.startswith("cs_ippp."))
        if set(head_state) != expected:
            raise ValueError("invalid AlloMIT {} compact head state keys".format(args.p3_pooling))
        incompatible = model.load_state_dict(head_state, strict=False)
        if set(incompatible.unexpected_keys):
            raise ValueError("unexpected compact head state keys")

    if use_fp16:
        model.half()
    if use_cuda:
        model.cuda()

    logger.info(args)

    model.eval()
    with torch.no_grad():
        task.test_p3_multi_pocket(model)


def cli_main():
    parser = options.get_validation_parser()
    parser.add_argument(
        "--test-task",
        default="P3_MULTI_POCKET",
        choices=["P3_MULTI_POCKET"],
        help="Screen the AlloVSBench test panels with candidate pockets.",
    )
    options.add_model_args(parser)
    args = options.parse_args_and_arch(parser)

    distributed_utils.call_main(args, main)


if __name__ == "__main__":
    cli_main()
