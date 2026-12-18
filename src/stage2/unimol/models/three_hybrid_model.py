"""HypSeek backbone with AlloMIT pocket calibration and score aggregation.

Paper flow: pocket_set_features_forward -> pocket-ligand matching -> CSPA score_ligands.
The final retrieval score adds pocket and sequence components with weights 1:1.
Legacy class, attribute and registry names are retained so published checkpoints
load unchanged. See README.md and configs/stage1.json, configs/stage2.json, and configs/infer.json for the paper configuration.
"""

import argparse
import types
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from unicore import utils
from unicore.modules import LayerNorm as UnicoreLayerNorm
from unicore.modules.multihead_attention import softmax_dropout
from unicore.data import Dictionary
from unicore.models import BaseUnicoreModel, register_model, register_model_architecture
from transformers import AutoTokenizer, AutoModelForMaskedLM
from .lorentz import exp_map0
from .cs_ippp import CSIPPP
from . import distributed as dist_utils
from .unimol import NonLinearHead, UniMolModel, base_architecture
import numpy as np
import math


class LoRALinear(nn.Linear):
    """Linear layer with a frozen base weight and a trainable LoRA delta."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__(base.in_features, base.out_features, bias=base.bias is not None)
        self.weight = base.weight
        self.bias = base.bias
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.lora_dropout = nn.Dropout(dropout)
        self.lora_scale = float(alpha) / float(rank)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        delta = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)
        return base + delta * self.lora_scale


class ProteinResidualAdapter(nn.Module):
    """Zero-initialized residual bottleneck adapter for an ESM hidden state."""

    def __init__(self, hidden_dim: int, bottleneck_dim: int, dropout: float):
        super().__init__()
        self.down = nn.Linear(hidden_dim, bottleneck_dim)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck_dim, hidden_dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, hidden_state):
        return self.up(self.dropout(self.activation(self.down(hidden_state))))


def _unimol_prefix_forward(self, query, key_padding_mask=None, attn_bias=None, return_attn=False):
    """Self-attention with learned key/value prefixes and unchanged query length."""
    bsz, tgt_len, embed_dim = query.size()
    q, k, v = self.in_proj(query).chunk(3, dim=-1)
    q = (
        q.view(bsz, tgt_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
        .contiguous()
        .view(bsz * self.num_heads, tgt_len, self.head_dim)
        * self.scaling
    )
    k = (
        k.view(bsz, tgt_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
        .contiguous()
        .view(bsz * self.num_heads, tgt_len, self.head_dim)
    )
    v = (
        v.view(bsz, tgt_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
        .contiguous()
        .view(bsz * self.num_heads, tgt_len, self.head_dim)
    )
    prefix_k = (
        self.prefix_key.unsqueeze(0)
        .expand(bsz, -1, -1, -1)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(bsz * self.num_heads, self.prefix_length, self.head_dim)
    )
    prefix_v = (
        self.prefix_value.unsqueeze(0)
        .expand(bsz, -1, -1, -1)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(bsz * self.num_heads, self.prefix_length, self.head_dim)
    )
    k = torch.cat((prefix_k.to(k.dtype), k), dim=1)
    v = torch.cat((prefix_v.to(v.dtype), v), dim=1)
    src_len = k.size(1)
    if key_padding_mask is not None and key_padding_mask.dim() == 0:
        key_padding_mask = None
    if key_padding_mask is not None:
        prefix_padding = key_padding_mask.new_zeros((bsz, self.prefix_length))
        key_padding_mask = torch.cat((prefix_padding, key_padding_mask), dim=1)
    attn_weights = torch.bmm(q, k.transpose(1, 2))
    if key_padding_mask is not None:
        attn_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
        attn_weights.masked_fill_(
            key_padding_mask.unsqueeze(1).unsqueeze(2).to(torch.bool), float("-inf")
        )
        attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)
    if attn_bias is not None:
        prefix_bias = attn_bias.new_zeros(
            (attn_bias.size(0), attn_bias.size(1), self.prefix_length)
        )
        attn_bias = torch.cat((prefix_bias, attn_bias), dim=-1)
    if not return_attn:
        attn = softmax_dropout(attn_weights, self.dropout, self.training, bias=attn_bias)
    else:
        if attn_bias is not None:
            attn_weights = attn_weights + attn_bias
        attn = softmax_dropout(attn_weights, self.dropout, self.training, inplace=False)
    output = torch.bmm(attn, v)
    output = (
        output.view(bsz, self.num_heads, tgt_len, self.head_dim)
        .transpose(1, 2)
        .contiguous()
        .view(bsz, tgt_len, embed_dim)
    )
    output = self.out_proj(output)
    if return_attn:
        # TransformerEncoderWithPair feeds the returned attention logits into the
        # next layer and finally reshapes them as [B, H, L, L].  Prefix tokens
        # are local K/V context for this layer, so do not leak their columns into
        # that pair-representation contract.
        return (
            output,
            attn_weights[..., self.prefix_length :],
            attn[..., self.prefix_length :],
        )
    return output


def _esm_prefix_forward(
    self,
    hidden_states,
    attention_mask=None,
    head_mask=None,
    encoder_hidden_states=None,
    encoder_attention_mask=None,
    past_key_value=None,
    output_attentions=False,
):
    """ESM self-attention with learned key/value prefixes."""
    if encoder_hidden_states is not None or past_key_value is not None:
        raise ValueError("prefix tuning supports ESM self-attention without cached states")
    mixed_query_layer = self.query(hidden_states)
    key_layer = self.transpose_for_scores(self.key(hidden_states))
    value_layer = self.transpose_for_scores(self.value(hidden_states))
    query_layer = self.transpose_for_scores(mixed_query_layer)
    query_layer = query_layer * self.attention_head_size**-0.5
    if self.position_embedding_type == "rotary":
        query_layer, key_layer = self.rotary_embeddings(query_layer, key_layer)
    bsz = hidden_states.size(0)
    prefix_key = (
        self.prefix_key.permute(1, 0, 2).unsqueeze(0).expand(bsz, -1, -1, -1).to(key_layer.dtype)
    )
    prefix_value = (
        self.prefix_value.permute(1, 0, 2)
        .unsqueeze(0)
        .expand(bsz, -1, -1, -1)
        .to(value_layer.dtype)
    )
    key_layer = torch.cat((prefix_key, key_layer), dim=2)
    value_layer = torch.cat((prefix_value, value_layer), dim=2)
    attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
    if attention_mask is not None:
        prefix_mask = attention_mask.new_zeros((*attention_mask.shape[:-1], self.prefix_length))
        attention_mask = torch.cat((prefix_mask, attention_mask), dim=-1)
        attention_scores = attention_scores + attention_mask
    attention_probs = nn.functional.softmax(attention_scores, dim=-1)
    attention_probs = self.dropout(attention_probs)
    if head_mask is not None:
        attention_probs = attention_probs * head_mask
    context_layer = torch.matmul(attention_probs.to(value_layer.dtype), value_layer)
    context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
    context_layer = context_layer.view(context_layer.size()[:-2] + (self.all_head_size,))
    return (context_layer, attention_probs) if output_attentions else (context_layer,)


def _attach_prefix(attention, prefix_length, esm=False):
    if prefix_length <= 0:
        raise ValueError("prefix length must be positive")
    attention.prefix_length = int(prefix_length)
    head_dim = attention.attention_head_size if esm else attention.head_dim
    num_heads = attention.num_attention_heads if esm else attention.num_heads
    attention.register_parameter(
        "prefix_key", nn.Parameter(torch.empty(prefix_length, num_heads, head_dim))
    )
    attention.register_parameter(
        "prefix_value", nn.Parameter(torch.empty(prefix_length, num_heads, head_dim))
    )
    nn.init.normal_(attention.prefix_key, mean=0.0, std=0.02)
    nn.init.normal_(attention.prefix_value, mean=0.0, std=0.02)
    forward = _esm_prefix_forward if esm else _unimol_prefix_forward
    attention.forward = types.MethodType(forward, attention)


@register_model("three_hybrid_model")
class ThreeHybridModel(BaseUnicoreModel):
    @staticmethod
    def add_args(parser):
        parser.add_argument(
            "--mol-pooler-dropout",
            type=float,
            metavar="D",
            help="dropout probability in the masked_lm pooler layers",
        )
        parser.add_argument(
            "--pocket-pooler-dropout",
            type=float,
            metavar="D",
            help="dropout probability in the masked_lm pooler layers",
        )
        parser.add_argument(
            "--pocket-encoder-layers",
            type=int,
            help="pocket encoder layers",
        )
        parser.add_argument(
            "--recycling",
            type=int,
            default=1,
            help="recycling nums of decoder",
        )
        parser.add_argument("--aperture-eta", type=float, default=1.2)
        parser.add_argument("--curv-init", type=float, default=1.0, help="initial curv")
        parser.add_argument("--learn-curv", action="store_true", help="learnable")
        parser.add_argument(
            "--ligand-peft-method",
            choices=[
                "none",
                "head_only",
                "lora_top2",
                "prefix_top2",
                "bitfit",
                "adapter_top2_b32",
                "unfreeze_last1",
                "layernorm_only",
            ],
            default="none",
        )
        parser.add_argument("--ligand-lora-rank", type=int, default=4)
        parser.add_argument("--ligand-lora-alpha", type=float, default=8.0)
        parser.add_argument("--ligand-lora-dropout", type=float, default=0.05)
        parser.add_argument("--ligand-prefix-length", type=int, default=8)
        parser.add_argument("--ligand-adapter-bottleneck", type=int, default=32)
        parser.add_argument("--ligand-adapter-dropout", type=float, default=0.05)
        parser.add_argument(
            "--ligand-peft-freeze-head",
            action="store_true",
            help="keep the original ligand projection head frozen during ligand PEFT",
        )
        parser.add_argument(
            "--pocket-peft-method",
            choices=[
                "none",
                "head_only",
                "lora_top2",
                "prefix_top2",
                "bitfit",
                "adapter_top2_b32",
                "unfreeze_last1",
                "layernorm_only",
                "full_ft",
            ],
            default="none",
        )
        parser.add_argument("--pocket-lora-rank", type=int, default=4)
        parser.add_argument("--pocket-lora-alpha", type=float, default=8.0)
        parser.add_argument("--pocket-lora-dropout", type=float, default=0.05)
        parser.add_argument("--pocket-prefix-length", type=int, default=8)
        parser.add_argument("--pocket-adapter-bottleneck", type=int, default=32)
        parser.add_argument("--pocket-adapter-dropout", type=float, default=0.05)
        parser.add_argument(
            "--pocket-peft-freeze-head",
            action="store_true",
            help="keep the original pocket projection head frozen during pocket PEFT",
        )

        parser.add_argument(
            "--protein-peft-method",
            choices=[
                "none",
                "head_only",
                "lora_top2",
                "prefix_top2",
                "bitfit",
                "adapter_top2_b32",
                "unfreeze_last1",
                "layernorm_only",
            ],
            default="none",
        )
        parser.add_argument("--protein-lora-rank", type=int, default=4)
        parser.add_argument("--protein-lora-alpha", type=float, default=8.0)
        parser.add_argument("--protein-lora-dropout", type=float, default=0.05)
        parser.add_argument("--protein-prefix-length", type=int, default=8)
        parser.add_argument("--protein-adapter-bottleneck", type=int, default=32)
        parser.add_argument("--protein-adapter-dropout", type=float, default=0.05)
        parser.add_argument(
            "--protein-peft-freeze-head",
            action="store_true",
            help="keep the original protein projection head frozen during protein PEFT",
        )
        parser.add_argument(
            "--p3-aggregation-mlp",
            action="store_true",
            help="apply the P3 residual MLP after feature-level pocket pooling",
        )
        parser.add_argument(
            "--p3-pooling",
            choices=["max", "mean", "adaptive_max_mean", "gated_attention", "cs_ippp"],
            default="max",
        )
        parser.add_argument("--p3-cs-ippp-hidden", type=int, default=32)
        parser.add_argument("--p3-cs-ippp-temperature", type=float, default=1.0)
        parser.add_argument(
            "--p3-ligand-score-aggregation",
            action="store_true",
            help="score every complete candidate pocket against each ligand before CS-IPPP aggregation",
        )
        parser.add_argument(
            "--p3-learnable-fusion",
            action="store_true",
            help="learn positive pocket and sequence score scales during P3 joint tuning",
        )
        parser.add_argument("--p3-max-mean-lambda-init", type=float, default=0.8)
        parser.add_argument("--p3-attention-hidden", type=int, default=32)
        parser.add_argument("--p3-aggregation-bottleneck", type=int, default=64)
        parser.add_argument("--p3-aggregation-dropout", type=float, default=0.05)
        parser.add_argument(
            "--p3-pocket-encode-chunk-size",
            type=int,
            default=0,
            help="encode flat P3 pocket bags in memory-safe chunks; 0 disables chunking",
        )
        parser.add_argument(
            "--p3-pocket-gradient-checkpointing",
            action="store_true",
            help="recompute pocket encoder activations during backward to reduce memory",
        )

    def __init__(self, args, mol_dictionary: Dictionary, pocket_dictionary: Dictionary):
        super().__init__()
        three_hybrid_architecture(args)

        self.args = args

        self.mol_model = UniMolModel(args.mol, mol_dictionary)
        self.pocket_model = UniMolModel(args.pocket, pocket_dictionary)
        self.tokenizer = AutoTokenizer.from_pretrained(
            "facebook/esm2_t12_35M_UR50D", use_fast=False
        )
        self.protein_model = AutoModelForMaskedLM.from_pretrained("facebook/esm2_t12_35M_UR50D")

        self.logit_scale = nn.Parameter(torch.ones([1], device="cuda") * np.log(13))
        self.mol_project = NonLinearHead(args.mol.encoder_embed_dim, 128, "relu")
        self.pocket_project = NonLinearHead(args.pocket.encoder_embed_dim, 128, "relu")
        self.protein_project = NonLinearHead(self.protein_model.config.hidden_size, 128, "relu")
        self.curv = nn.Parameter(
            torch.tensor([args.curv_init]).log(), requires_grad=args.learn_curv
        )
        self._curv_minmax = {
            "max": math.log(args.curv_init * 10),
            "min": math.log(args.curv_init / 10),
        }

        self.mol_alpha = nn.Parameter(torch.tensor([128**-0.5]).log(), requires_grad=True)
        self.pocket_alpha = nn.Parameter(torch.tensor([128**-0.5]).log(), requires_grad=True)
        self.protein_alpha = nn.Parameter(torch.tensor([128**-0.5]).log(), requires_grad=True)
        self.pocket_set_mlp = nn.Sequential(
            nn.Linear(128, args.p3_aggregation_bottleneck),
            nn.ReLU(),
            nn.Dropout(args.p3_aggregation_dropout),
            nn.Linear(args.p3_aggregation_bottleneck, 128),
        )
        nn.init.zeros_(self.pocket_set_mlp[-1].weight)
        nn.init.zeros_(self.pocket_set_mlp[-1].bias)
        if args.p3_pooling == "adaptive_max_mean":
            lambda_init = float(args.p3_max_mean_lambda_init)
            if not 0.0 < lambda_init < 1.0:
                raise ValueError("--p3-max-mean-lambda-init must be strictly between 0 and 1")
            self.p3_max_mean_lambda_logit = nn.Parameter(
                torch.tensor([math.log(lambda_init / (1.0 - lambda_init))])
            )
        if args.p3_pooling == "gated_attention":
            self.pocket_attention_v = nn.Linear(128, args.p3_attention_hidden)
            self.pocket_attention_u = nn.Linear(128, args.p3_attention_hidden)
            self.pocket_attention_w = nn.Linear(args.p3_attention_hidden, 1)
            nn.init.zeros_(self.pocket_attention_w.weight)
            nn.init.zeros_(self.pocket_attention_w.bias)
        if args.p3_pooling == "cs_ippp":
            self.cs_ippp = CSIPPP(
                dim=128,
                hidden_dim=getattr(args, "p3_cs_ippp_hidden", 32),
                temperature=getattr(args, "p3_cs_ippp_temperature", 1.0),
            )
        if getattr(args, "p3_learnable_fusion", False):
            self.p3_fusion_log_pocket = nn.Parameter(torch.zeros(1))
            self.p3_fusion_log_sequence = nn.Parameter(torch.zeros(1))
        self._p3_aggregation_only_configured = False
        self._p3_joint_peft_configured = False
        self._p3_multibranch_peft_configured = False
        self._p3_multibranch_train_branches = set()
        self._p3_multibranch_train_aggregation = False

        # Track which encoder branches are trainable.
        self.ligand_peft_method = args.ligand_peft_method
        self.ligand_peft_freeze_head = getattr(args, "ligand_peft_freeze_head", False)
        self.pocket_peft_method = args.pocket_peft_method
        self.pocket_peft_freeze_head = getattr(args, "pocket_peft_freeze_head", False)
        self._ligand_peft_configured = False
        self._pocket_peft_configured = False
        if self.ligand_peft_method == "adapter_top2_b32":
            for adapter in self.mol_model.encoder.adapters.values():
                nn.init.zeros_(adapter.up.weight)
                nn.init.zeros_(adapter.up.bias)
        if self.ligand_peft_method == "lora_top2":
            for layer_idx in (13, 14):
                attention = self.mol_model.encoder.layers[layer_idx].self_attn
                attention.in_proj = LoRALinear(
                    attention.in_proj,
                    rank=args.ligand_lora_rank,
                    alpha=args.ligand_lora_alpha,
                    dropout=args.ligand_lora_dropout,
                )
        if self.ligand_peft_method == "prefix_top2":
            for layer_idx in (13, 14):
                _attach_prefix(
                    self.mol_model.encoder.layers[layer_idx].self_attn,
                    args.ligand_prefix_length,
                )
        if self.pocket_peft_method == "adapter_top2_b32":
            for adapter in self.pocket_model.encoder.adapters.values():
                nn.init.zeros_(adapter.up.weight)
                nn.init.zeros_(adapter.up.bias)
        if self.pocket_peft_method == "lora_top2":
            for layer_idx in (13, 14):
                attention = self.pocket_model.encoder.layers[layer_idx].self_attn
                attention.in_proj = LoRALinear(
                    attention.in_proj,
                    rank=args.pocket_lora_rank,
                    alpha=args.pocket_lora_alpha,
                    dropout=args.pocket_lora_dropout,
                )
        if self.pocket_peft_method == "prefix_top2":
            for layer_idx in (13, 14):
                _attach_prefix(
                    self.pocket_model.encoder.layers[layer_idx].self_attn,
                    args.pocket_prefix_length,
                )
        self.protein_peft_method = args.protein_peft_method
        self.protein_peft_freeze_head = getattr(args, "protein_peft_freeze_head", False)
        self._protein_peft_configured = False
        if self.protein_peft_method == "adapter_top2_b32":
            hidden_dim = self.protein_model.config.hidden_size
            self.protein_adapters = nn.ModuleDict(
                {
                    str(layer_idx): ProteinResidualAdapter(
                        hidden_dim,
                        args.protein_adapter_bottleneck,
                        args.protein_adapter_dropout,
                    )
                    for layer_idx in (10, 11)
                }
            )
            self._protein_adapter_handles = []
            for layer_idx in (10, 11):
                adapter = self.protein_adapters[str(layer_idx)]

                def apply_adapter(module, inputs, output, adapter=adapter):
                    hidden_state = output[0]
                    adapted = hidden_state + adapter(hidden_state)
                    return (adapted,) + output[1:]

                self._protein_adapter_handles.append(
                    self.protein_model.esm.encoder.layer[layer_idx].register_forward_hook(
                        apply_adapter
                    )
                )
        if self.protein_peft_method == "lora_top2":
            for layer_idx in (10, 11):
                attention = self.protein_model.esm.encoder.layer[layer_idx].attention.self
                attention.query = LoRALinear(
                    attention.query,
                    rank=args.protein_lora_rank,
                    alpha=args.protein_lora_alpha,
                    dropout=args.protein_lora_dropout,
                )
                attention.value = LoRALinear(
                    attention.value,
                    rank=args.protein_lora_rank,
                    alpha=args.protein_lora_alpha,
                    dropout=args.protein_lora_dropout,
                )
        if self.protein_peft_method == "prefix_top2":
            for layer_idx in (10, 11):
                _attach_prefix(
                    self.protein_model.esm.encoder.layer[layer_idx].attention.self,
                    args.protein_prefix_length,
                    esm=True,
                )

    @classmethod
    def build_model(cls, args, task):
        """Build a new model instance."""
        return cls(args, task.dictionary, task.pocket_dictionary)

    def get_dist_features(self, dist, et, flag):
        if flag == "mol":
            n_node = dist.size(-1)
            gbf_feature = self.mol_model.gbf(dist, et)
            gbf_result = self.mol_model.gbf_proj(gbf_feature)
            graph_attn_bias = gbf_result
            graph_attn_bias = graph_attn_bias.permute(0, 3, 1, 2).contiguous()
            graph_attn_bias = graph_attn_bias.view(-1, n_node, n_node)
            return graph_attn_bias
        else:
            n_node = dist.size(-1)
            gbf_feature = self.pocket_model.gbf(dist, et)
            gbf_result = self.pocket_model.gbf_proj(gbf_feature)
            graph_attn_bias = gbf_result
            graph_attn_bias = graph_attn_bias.permute(0, 3, 1, 2).contiguous()
            graph_attn_bias = graph_attn_bias.view(-1, n_node, n_node)
            return graph_attn_bias

    def forward(
        self,
        mol_src_tokens,
        mol_src_distance,
        mol_src_edge_type,
        pocket_src_tokens,
        pocket_src_distance,
        pocket_src_edge_type,
        protein_sequences,
        encode=False,
        masked_tokens=None,
        features_only=True,
        is_train=True,
        **kwargs,
    ):

        self.mol_alpha.data = torch.clamp(self.mol_alpha.data, max=0.0)
        self.pocket_alpha.data = torch.clamp(self.pocket_alpha.data, max=0.0)
        self.protein_alpha.data = torch.clamp(self.protein_alpha.data, max=0.0)
        self.curv.data = torch.clamp(self.curv.data, **self._curv_minmax)
        κ = self.curv.exp()
        pocket_bag_sizes = kwargs.get("pocket_bag_sizes")
        if pocket_bag_sizes is not None:
            h_mol = self.mol_forward(
                mol_src_tokens=mol_src_tokens,
                mol_src_distance=mol_src_distance,
                mol_src_edge_type=mol_src_edge_type,
            )
            if getattr(self.args, "p3_ligand_score_aggregation", False):
                h_poc = self.pocket_ligand_score_forward(
                    pocket_src_tokens=pocket_src_tokens,
                    pocket_src_distance=pocket_src_distance,
                    pocket_src_edge_type=pocket_src_edge_type,
                    pocket_bag_sizes=pocket_bag_sizes,
                    h_mol=h_mol,
                )
            else:
                h_poc = self.pocket_set_forward(
                    pocket_src_tokens=pocket_src_tokens,
                    pocket_src_distance=pocket_src_distance,
                    pocket_src_edge_type=pocket_src_edge_type,
                    pocket_bag_sizes=pocket_bag_sizes,
                )
            h_prot = self.protein_forward(protein_sequences=protein_sequences)
            return h_prot, h_poc, h_mol
        # ——— Mol ———
        mol_padding_mask = mol_src_tokens.eq(self.mol_model.padding_idx)
        mol_x = self.mol_model.embed_tokens(mol_src_tokens)
        mol_graph_attn_bias = self.get_dist_features(mol_src_distance, mol_src_edge_type, "mol")
        mol_outputs = self.mol_model.encoder(
            mol_x, padding_mask=mol_padding_mask, attn_mask=mol_graph_attn_bias
        )
        mol_rep_eu = mol_outputs[0][:, 0, :]
        u_mol = self.mol_project(mol_rep_eu)  # [B_m, 128]
        u_mol = u_mol * self.mol_alpha.exp()  # [B_m, 128]

        # ——— Pocket ———
        poc_padding_mask = pocket_src_tokens.eq(self.pocket_model.padding_idx)
        poc_x = self.pocket_model.embed_tokens(pocket_src_tokens)
        poc_graph_attn_bias = self.get_dist_features(
            pocket_src_distance, pocket_src_edge_type, "pocket"
        )
        poc_outputs = self.pocket_model.encoder(
            poc_x, padding_mask=poc_padding_mask, attn_mask=poc_graph_attn_bias
        )
        poc_rep_eu = poc_outputs[0][:, 0, :]
        u_poc = self.pocket_project(poc_rep_eu)  # [B_c, 128]
        u_poc = u_poc * self.pocket_alpha.exp()  # [B_c, 128]

        # ——— Protein ———
        inputs = self.tokenizer(
            protein_sequences,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=512,
        )
        for k, v in inputs.items():
            inputs[k] = v.cuda()
        prot_outputs = self.protein_model(**inputs, output_hidden_states=True)
        prot_hidden_states = prot_outputs.hidden_states[-1]
        prot_rep_eu = prot_hidden_states[:, 0, :]
        u_prot = self.protein_project(prot_rep_eu)  # [B_pr, 128]
        u_prot = u_prot * self.protein_alpha.exp()  # [B_pr, 128]

        with torch.autocast(u_mol.device.type, dtype=torch.float32):
            h_mol = exp_map0(u_mol, κ)
            h_poc = exp_map0(u_poc, κ)
            h_prot = exp_map0(u_prot, κ)
        return h_prot, h_poc, h_mol

    def pocket_mol_forward(
        self,
        mol_src_tokens,
        mol_src_distance,
        mol_src_edge_type,
        pocket_src_tokens,
        pocket_src_distance,
        pocket_src_edge_type,
        **kwargs,
    ):
        """Pocket-only P1 path; the protein sequence encoder is never called."""
        self.mol_alpha.data = torch.clamp(self.mol_alpha.data, max=0.0)
        self.pocket_alpha.data = torch.clamp(self.pocket_alpha.data, max=0.0)
        self.curv.data = torch.clamp(self.curv.data, **self._curv_minmax)
        h_mol = self.mol_forward(
            mol_src_tokens=mol_src_tokens,
            mol_src_distance=mol_src_distance,
            mol_src_edge_type=mol_src_edge_type,
        )
        h_poc = self.pocket_forward(
            pocket_src_tokens=pocket_src_tokens,
            pocket_src_distance=pocket_src_distance,
            pocket_src_edge_type=pocket_src_edge_type,
        )
        return h_poc, h_mol

    # Freeze the backbone before enabling the requested branch parameters.
    def configure_ligand_peft(self):
        """Freeze the full model, then enable the method-specific whitelist."""
        method = self.ligand_peft_method
        if method == "none":
            return
        for parameter in self.parameters():
            parameter.requires_grad = False
        if not self.ligand_peft_freeze_head:
            for parameter in self.mol_project.parameters():
                parameter.requires_grad = True
        if method == "lora_top2":
            for name, parameter in self.mol_model.named_parameters():
                if name.endswith(("lora_A", "lora_B")):
                    parameter.requires_grad = True
        elif method == "prefix_top2":
            for name, parameter in self.mol_model.named_parameters():
                if name.endswith(("prefix_key", "prefix_value")):
                    parameter.requires_grad = True
        elif method == "bitfit":
            for name, parameter in self.mol_model.named_parameters():
                if name.endswith(".bias"):
                    parameter.requires_grad = True
        elif method == "adapter_top2_b32":
            for parameter in self.mol_model.encoder.adapters.parameters():
                parameter.requires_grad = True
        elif method == "layernorm_only":
            expected_ln = self.expected_ligand_layernorm_parameter_names()
            for name, parameter in self.named_parameters():
                if name in expected_ln:
                    parameter.requires_grad = True
        elif method == "unfreeze_last1":
            for parameter in self.mol_model.encoder.layers[14].parameters():
                parameter.requires_grad = True
        elif method != "head_only":
            raise ValueError("unknown ligand PEFT method: {}".format(method))
        self._ligand_peft_configured = True
        self._enforce_ligand_peft_modes(True)

    def expected_ligand_peft_parameter_names(self):
        method = self.ligand_peft_method
        names = set()
        if not self.ligand_peft_freeze_head:
            names.update(
                name for name, _ in self.named_parameters() if name.startswith("mol_project.")
            )
        if method == "lora_top2":
            names.update(
                name
                for name, _ in self.named_parameters()
                if name.startswith("mol_model.encoder.layers.")
                and name.endswith(("lora_A", "lora_B"))
            )
        elif method == "prefix_top2":
            names.update(
                name
                for name, _ in self.named_parameters()
                if name.startswith("mol_model.encoder.layers.")
                and name.endswith(("prefix_key", "prefix_value"))
            )
        elif method == "bitfit":
            names.update(
                name
                for name, _ in self.named_parameters()
                if name.startswith("mol_model.") and name.endswith(".bias")
            )
        elif method == "adapter_top2_b32":
            names.update(
                name
                for name, _ in self.named_parameters()
                if name.startswith("mol_model.encoder.adapters.")
            )
        elif method == "layernorm_only":
            names.update(self.expected_ligand_layernorm_parameter_names())
        elif method == "unfreeze_last1":
            names.update(
                name
                for name, _ in self.named_parameters()
                if name.startswith("mol_model.encoder.layers.14.")
            )
        return names

    def configure_pocket_peft(self):
        """Freeze the full model, then enable only the pocket-side whitelist."""
        method = self.pocket_peft_method
        if method == "none":
            return
        for parameter in self.parameters():
            parameter.requires_grad = False
        if not self.pocket_peft_freeze_head:
            for parameter in self.pocket_project.parameters():
                parameter.requires_grad = True
        if method == "lora_top2":
            for name, parameter in self.pocket_model.named_parameters():
                if name.endswith(("lora_A", "lora_B")):
                    parameter.requires_grad = True
        elif method == "prefix_top2":
            for name, parameter in self.pocket_model.named_parameters():
                if name.endswith(("prefix_key", "prefix_value")):
                    parameter.requires_grad = True
        elif method == "bitfit":
            for name, parameter in self.pocket_model.named_parameters():
                if name.endswith(".bias"):
                    parameter.requires_grad = True
        elif method == "adapter_top2_b32":
            for parameter in self.pocket_model.encoder.adapters.parameters():
                parameter.requires_grad = True
        elif method == "unfreeze_last1":
            for parameter in self.pocket_model.encoder.layers[14].parameters():
                parameter.requires_grad = True
        elif method == "layernorm_only":
            expected_ln = self.expected_pocket_layernorm_parameter_names()
            for name, parameter in self.named_parameters():
                if name in expected_ln:
                    parameter.requires_grad = True
        elif method != "head_only":
            raise ValueError("unknown pocket PEFT method: {}".format(method))
        self._pocket_peft_configured = True
        self._enforce_pocket_peft_modes(True)

    def expected_pocket_peft_parameter_names(self):
        method = self.pocket_peft_method
        names = set()
        if not self.pocket_peft_freeze_head:
            names.update(
                name for name, _ in self.named_parameters() if name.startswith("pocket_project.")
            )
        if method == "lora_top2":
            names.update(
                name
                for name, _ in self.named_parameters()
                if name.startswith("pocket_model.encoder.layers.")
                and name.endswith(("lora_A", "lora_B"))
            )
        elif method == "prefix_top2":
            names.update(
                name
                for name, _ in self.named_parameters()
                if name.startswith("pocket_model.encoder.layers.")
                and name.endswith(("prefix_key", "prefix_value"))
            )
        elif method == "bitfit":
            names.update(
                name
                for name, _ in self.named_parameters()
                if name.startswith("pocket_model.") and name.endswith(".bias")
            )
        elif method == "adapter_top2_b32":
            names.update(
                name
                for name, _ in self.named_parameters()
                if name.startswith("pocket_model.encoder.adapters.")
            )
        elif method == "unfreeze_last1":
            names.update(
                name
                for name, _ in self.named_parameters()
                if name.startswith("pocket_model.encoder.layers.14.")
            )
        elif method == "layernorm_only":
            names.update(self.expected_pocket_layernorm_parameter_names())
        elif method == "full_ft":
            names.update(
                name
                for name, _ in self.named_parameters()
                if name.startswith("pocket_model.")
                and not name.startswith("pocket_model.encoder.adapters.")
            )
        return names

    def configure_protein_peft(self):
        """Freeze the full model, then enable only the protein-side whitelist."""
        method = self.protein_peft_method
        if method == "none":
            return
        for parameter in self.parameters():
            parameter.requires_grad = False
        if not self.protein_peft_freeze_head:
            for parameter in self.protein_project.parameters():
                parameter.requires_grad = True
        if method == "lora_top2":
            for name, parameter in self.protein_model.named_parameters():
                if name.endswith(("lora_A", "lora_B")):
                    parameter.requires_grad = True
        elif method == "prefix_top2":
            for name, parameter in self.protein_model.named_parameters():
                if name.endswith(("prefix_key", "prefix_value")):
                    parameter.requires_grad = True
        elif method == "bitfit":
            for name, parameter in self.protein_model.named_parameters():
                if name.startswith("esm.") and name.endswith(".bias"):
                    parameter.requires_grad = True
        elif method == "adapter_top2_b32":
            for parameter in self.protein_adapters.parameters():
                parameter.requires_grad = True
        elif method == "layernorm_only":
            expected_ln = self.expected_protein_layernorm_parameter_names()
            for name, parameter in self.named_parameters():
                if name in expected_ln:
                    parameter.requires_grad = True
        elif method == "unfreeze_last1":
            for parameter in self.protein_model.esm.encoder.layer[11].parameters():
                parameter.requires_grad = True
        elif method != "head_only":
            raise ValueError("unknown protein PEFT method: {}".format(method))
        self._protein_peft_configured = True
        self._enforce_protein_peft_modes(True)

    def expected_protein_peft_parameter_names(self):
        method = self.protein_peft_method
        names = set()
        if not self.protein_peft_freeze_head:
            names.update(
                name for name, _ in self.named_parameters() if name.startswith("protein_project.")
            )
        if method == "lora_top2":
            names.update(
                name
                for name, _ in self.named_parameters()
                if name.startswith("protein_model.esm.encoder.layer.")
                and name.endswith(("lora_A", "lora_B"))
            )
        elif method == "prefix_top2":
            names.update(
                name
                for name, _ in self.named_parameters()
                if name.startswith("protein_model.esm.encoder.layer.")
                and name.endswith(("prefix_key", "prefix_value"))
            )
        elif method == "bitfit":
            names.update(
                name
                for name, _ in self.named_parameters()
                if name.startswith("protein_model.esm.") and name.endswith(".bias")
            )
        elif method == "adapter_top2_b32":
            names.update(
                name for name, _ in self.named_parameters() if name.startswith("protein_adapters.")
            )
        elif method == "layernorm_only":
            names.update(self.expected_protein_layernorm_parameter_names())
        elif method == "unfreeze_last1":
            names.update(
                name
                for name, _ in self.named_parameters()
                if name.startswith("protein_model.esm.encoder.layer.11.")
            )
        return names

    def expected_protein_layernorm_parameter_names(self):
        """LayerNorm parameters on the ESM hidden-state path (exclude the LM head)."""
        names = set()
        for module_name, module in self.protein_model.esm.named_modules():
            if isinstance(module, nn.LayerNorm):
                prefix = "protein_model.esm"
                if module_name:
                    prefix += "." + module_name
                for parameter_name, _ in module.named_parameters(recurse=False):
                    names.add(prefix + "." + parameter_name)
        return names

    def expected_ligand_layernorm_parameter_names(self):
        """LayerNorm parameters on the ligand encoder only."""
        names = set()
        for module_name, module in self.mol_model.encoder.named_modules():
            if isinstance(module, (nn.LayerNorm, UnicoreLayerNorm)):
                prefix = "mol_model.encoder"
                if module_name:
                    prefix += "." + module_name
                for parameter_name, _ in module.named_parameters(recurse=False):
                    names.add(prefix + "." + parameter_name)
        return names

    def expected_pocket_layernorm_parameter_names(self):
        """LayerNorm parameters on the pocket encoder only."""
        names = set()
        for module_name, module in self.pocket_model.encoder.named_modules():
            if isinstance(module, (nn.LayerNorm, UnicoreLayerNorm)):
                prefix = "pocket_model.encoder"
                if module_name:
                    prefix += "." + module_name
                for parameter_name, _ in module.named_parameters(recurse=False):
                    names.add(prefix + "." + parameter_name)
        return names

    def expected_p3_multibranch_peft_parameter_names(
        self, train_branches=None, train_aggregation=None
    ):
        """Return the exact whitelist for the branches trainable in this stage."""
        branches = set(train_branches or self._p3_multibranch_train_branches)
        unknown = branches - {"ligand", "pocket", "sequence"}
        if unknown:
            raise ValueError("unknown P3 train branches: {}".format(sorted(unknown)))
        names = set()
        if "ligand" in branches:
            names |= self.expected_ligand_peft_parameter_names()
        if "pocket" in branches:
            names |= self.expected_pocket_peft_parameter_names()
        if "sequence" in branches:
            names |= self.expected_protein_peft_parameter_names()
        if train_aggregation is None:
            train_aggregation = self._p3_multibranch_train_aggregation
        if train_aggregation:
            names |= self.expected_p3_aggregation_parameter_names()
        return names

    def expected_p3_multibranch_structural_parameter_names(self):
        """PEFT tensors that are absent from an unmodified parent checkpoint."""
        names = set()
        if self.ligand_peft_method == "lora_top2":
            names |= {
                name
                for name, _ in self.named_parameters()
                if name.startswith("mol_model.encoder.layers.")
                and name.endswith(("lora_A", "lora_B"))
            }
        elif self.ligand_peft_method == "prefix_top2":
            names |= {
                name
                for name, _ in self.named_parameters()
                if name.startswith("mol_model.encoder.layers.")
                and name.endswith(("prefix_key", "prefix_value"))
            }
        elif self.ligand_peft_method == "adapter_top2_b32":
            names |= {
                name
                for name, _ in self.named_parameters()
                if name.startswith("mol_model.encoder.adapters.")
            }
        if self.pocket_peft_method == "lora_top2":
            names |= {
                name
                for name, _ in self.named_parameters()
                if name.startswith("pocket_model.encoder.layers.")
                and name.endswith(("lora_A", "lora_B"))
            }
        elif self.pocket_peft_method == "prefix_top2":
            names |= {
                name
                for name, _ in self.named_parameters()
                if name.startswith("pocket_model.encoder.layers.")
                and name.endswith(("prefix_key", "prefix_value"))
            }
        elif self.pocket_peft_method == "adapter_top2_b32":
            names |= {
                name
                for name, _ in self.named_parameters()
                if name.startswith("pocket_model.encoder.adapters.")
            }
        if self.protein_peft_method == "lora_top2":
            names |= {
                name
                for name, _ in self.named_parameters()
                if name.startswith("protein_model.esm.encoder.layer.")
                and name.endswith(("lora_A", "lora_B"))
            }
        elif self.protein_peft_method == "prefix_top2":
            names |= {
                name
                for name, _ in self.named_parameters()
                if name.startswith("protein_model.esm.encoder.layer.")
                and name.endswith(("prefix_key", "prefix_value"))
            }
        elif self.protein_peft_method == "adapter_top2_b32":
            names |= {
                name for name, _ in self.named_parameters() if name.startswith("protein_adapters.")
            }
        return names

    def configure_p3_multibranch_peft(self, train_branches, train_aggregation=False):
        """Freeze the model, then enable only the requested branch whitelists."""
        branches = set(train_branches)
        methods = {
            "ligand": self.ligand_peft_method,
            "pocket": self.pocket_peft_method,
            "sequence": self.protein_peft_method,
        }
        if not branches:
            raise ValueError("P3 multibranch PEFT requires at least one train branch")
        for branch in branches:
            if methods.get(branch, "none") == "none":
                raise ValueError("train branch {} has method=none".format(branch))
        expected_names = self.expected_p3_multibranch_peft_parameter_names(
            branches, train_aggregation=train_aggregation
        )
        for name, parameter in self.named_parameters():
            parameter.requires_grad = name in expected_names
        self._p3_multibranch_train_branches = branches
        self._p3_multibranch_train_aggregation = bool(train_aggregation)
        self._p3_multibranch_peft_configured = True
        self._enforce_p3_multibranch_peft_modes(True)

    def expected_p3_fusion_parameter_names(self):
        if not getattr(self.args, "p3_learnable_fusion", False):
            return set()
        return {"p3_fusion_log_pocket", "p3_fusion_log_sequence"}

    def p3_fusion_scales(self):
        if not getattr(self.args, "p3_learnable_fusion", False):
            one = self.curv.new_ones(())
            return one, one
        return (
            self.p3_fusion_log_pocket.clamp(-3.0, 3.0).exp(),
            self.p3_fusion_log_sequence.clamp(-3.0, 3.0).exp(),
        )

    def expected_p3_joint_peft_parameter_names(self):
        if self.protein_peft_method not in {"none", "layernorm_only"}:
            raise ValueError(
                "P3 joint PEFT requires frozen protein or LayerNorm-only protein tuning"
            )
        names = (
            self.expected_p3_aggregation_parameter_names()
            | self.expected_p3_fusion_parameter_names()
        )
        if self.pocket_peft_method != "none":
            names |= self.expected_pocket_peft_parameter_names()
        if self.protein_peft_method == "layernorm_only":
            names |= self.expected_protein_layernorm_parameter_names()
        return names

    def configure_p3_joint_peft(self):
        """Train P3 aggregation/fusion and optional pocket or ESM LayerNorm parameters."""
        if self.pocket_peft_method not in {
            "none",
            "head_only",
            "lora_top2",
            "bitfit",
            "adapter_top2_b32",
            "unfreeze_last1",
            "layernorm_only",
            "full_ft",
        }:
            raise ValueError(
                "unsupported P3 joint pocket method: {}".format(self.pocket_peft_method)
            )
        if self.pocket_peft_method == "head_only" and self.pocket_peft_freeze_head:
            raise ValueError("P3 head-only requires the original pocket head to be trainable")
        if (
            self.pocket_peft_method not in {"none", "head_only"}
            and not self.pocket_peft_freeze_head
        ):
            raise ValueError("P3 encoder PEFT requires the original pocket head to stay frozen")
        expected_names = self.expected_p3_joint_peft_parameter_names()
        for name, parameter in self.named_parameters():
            parameter.requires_grad = name in expected_names
        self._pocket_peft_configured = self.pocket_peft_method != "none"
        self._protein_peft_configured = self.protein_peft_method != "none"
        self._p3_joint_peft_configured = True
        self._enforce_p3_joint_peft_modes(True)

    def configure_p3_aggregation_only(self):
        """Freeze inherited branches and train the selected pooler and residual MLP."""
        for parameter in self.parameters():
            parameter.requires_grad = False
        expected_names = self.expected_p3_aggregation_parameter_names()
        for name, parameter in self.named_parameters():
            parameter.requires_grad = name in expected_names
        self._p3_aggregation_only_configured = True
        self._enforce_p3_aggregation_modes(True)

    def expected_p3_aggregation_parameter_names(self):
        names = {name for name, _ in self.named_parameters() if name.startswith("pocket_set_mlp.")}
        if self.args.p3_pooling == "adaptive_max_mean":
            names.add("p3_max_mean_lambda_logit")
        if self.args.p3_pooling == "gated_attention":
            names.update(
                name for name, _ in self.named_parameters() if name.startswith("pocket_attention_")
            )
        if self.args.p3_pooling == "cs_ippp":
            names.update(name for name, _ in self.named_parameters() if name.startswith("cs_ippp."))
        return names

    def load_cs_ippp_checkpoint(self, state, initialize_pooler=False):
        """Load a full CS-IPPP model, or a parent for a complete head overlay."""
        if self.args.p3_pooling != "cs_ippp":
            raise ValueError("CS-IPPP checkpoint loading requires cs_ippp pooling")
        incompatible = self.load_state_dict(state, strict=False)
        new_keys = {name for name in self.state_dict() if name.startswith("cs_ippp.")}
        missing = set(incompatible.missing_keys)
        head_keys = new_keys | {
            name for name in self.state_dict() if name.startswith("pocket_set_mlp.")
        }
        allowed = (set(), new_keys, head_keys) if initialize_pooler else (set(),)
        if missing not in allowed or incompatible.unexpected_keys:
            raise RuntimeError(
                "CS-IPPP checkpoint mismatch: missing={} unexpected={}".format(
                    sorted(missing), sorted(incompatible.unexpected_keys)
                )
            )
        return incompatible

    def initialize_cs_ippp_from_hypseek(self, state):
        """Stage 1 starts with HypSeek weights and a newly initialized head."""
        if any(name.startswith(("cs_ippp.", "pocket_set_mlp.")) for name in state):
            raise ValueError(
                "Stage 1 requires original HypSeek without an existing aggregation head"
            )
        incompatible = self.load_cs_ippp_checkpoint(state, initialize_pooler=True)
        expected = {
            name for name in self.state_dict() if name.startswith(("cs_ippp.", "pocket_set_mlp."))
        }
        if set(incompatible.missing_keys) != expected:
            raise RuntimeError("Stage 1 must initialize the entire CS-IPPP and residual MLP head")
        return incompatible

    def p3_max_mean_lambda(self):
        """Return the learnable global Max-Mean mixing weight in (0, 1)."""
        if self.args.p3_pooling != "adaptive_max_mean":
            raise RuntimeError("Max-Mean lambda is only defined for adaptive_max_mean pooling")
        return torch.sigmoid(self.p3_max_mean_lambda_logit)

    # Keep the frozen branches in evaluation mode during training.
    def _enforce_ligand_peft_modes(self, mode):
        if not self._ligand_peft_configured:
            return
        self.pocket_model.eval()
        self.pocket_project.eval()
        self.protein_model.eval()
        self.protein_project.eval()
        self.mol_model.eval()
        if self.ligand_peft_freeze_head:
            self.mol_project.eval()
        else:
            self.mol_project.train(mode)
        if self.ligand_peft_method == "lora_top2":
            for layer_idx in (13, 14):
                self.mol_model.encoder.layers[layer_idx].self_attn.in_proj.train(mode)
        elif self.ligand_peft_method == "prefix_top2":
            for layer_idx in (13, 14):
                self.mol_model.encoder.layers[layer_idx].self_attn.train(mode)
        elif self.ligand_peft_method == "adapter_top2_b32":
            self.mol_model.encoder.adapters.train(mode)
        elif self.ligand_peft_method == "layernorm_only":
            for module in self.mol_model.encoder.modules():
                if isinstance(module, (nn.LayerNorm, UnicoreLayerNorm)):
                    module.train(mode)
        elif self.ligand_peft_method == "unfreeze_last1":
            self.mol_model.encoder.layers[14].train(mode)

    def _enforce_pocket_peft_modes(self, mode):
        if not self._pocket_peft_configured:
            return
        self.mol_model.eval()
        self.mol_project.eval()
        self.protein_model.eval()
        self.protein_project.eval()
        self.pocket_model.eval()
        if self.pocket_peft_freeze_head:
            self.pocket_project.eval()
        else:
            self.pocket_project.train(mode)
        if self.pocket_peft_method == "lora_top2":
            for layer_idx in (13, 14):
                self.pocket_model.encoder.layers[layer_idx].self_attn.in_proj.train(mode)
        elif self.pocket_peft_method == "prefix_top2":
            for layer_idx in (13, 14):
                self.pocket_model.encoder.layers[layer_idx].self_attn.train(mode)
        elif self.pocket_peft_method == "adapter_top2_b32":
            self.pocket_model.encoder.adapters.train(mode)
        elif self.pocket_peft_method == "unfreeze_last1":
            self.pocket_model.encoder.layers[14].train(mode)
        elif self.pocket_peft_method == "layernorm_only":
            for module in self.pocket_model.encoder.modules():
                if isinstance(module, (nn.LayerNorm, UnicoreLayerNorm)):
                    module.train(mode)

    def _enforce_protein_peft_modes(self, mode):
        if not self._protein_peft_configured:
            return
        self.mol_model.eval()
        self.mol_project.eval()
        self.pocket_model.eval()
        self.pocket_project.eval()
        self.protein_model.eval()
        if self.protein_peft_freeze_head:
            self.protein_project.eval()
        else:
            self.protein_project.train(mode)
        if self.protein_peft_method == "lora_top2":
            for layer_idx in (10, 11):
                attention = self.protein_model.esm.encoder.layer[layer_idx].attention.self
                attention.query.train(mode)
                attention.value.train(mode)
        elif self.protein_peft_method == "prefix_top2":
            for layer_idx in (10, 11):
                self.protein_model.esm.encoder.layer[layer_idx].attention.self.train(mode)
        elif self.protein_peft_method == "adapter_top2_b32":
            self.protein_adapters.train(mode)
        elif self.protein_peft_method == "layernorm_only":
            for module in self.protein_model.esm.modules():
                if isinstance(module, nn.LayerNorm):
                    module.train(mode)
        elif self.protein_peft_method == "unfreeze_last1":
            self.protein_model.esm.encoder.layer[11].train(mode)

    def _enforce_p3_aggregation_modes(self, mode):
        if not self._p3_aggregation_only_configured:
            return
        self.mol_model.eval()
        self.mol_project.eval()
        self.pocket_model.eval()
        self.pocket_project.eval()
        self.protein_model.eval()
        self.protein_project.eval()
        self.pocket_set_mlp.train(mode)
        if self.args.p3_pooling == "cs_ippp":
            self.cs_ippp.train(mode)
        if self.args.p3_pooling == "gated_attention":
            self.pocket_attention_v.train(mode)
            self.pocket_attention_u.train(mode)
            self.pocket_attention_w.train(mode)

    def _enforce_p3_joint_peft_modes(self, mode):
        if not self._p3_joint_peft_configured:
            return
        self.mol_model.eval()
        self.mol_project.eval()
        self.pocket_model.eval()
        self.protein_model.eval()
        self.protein_project.eval()
        self.pocket_set_mlp.train(mode)
        if self.args.p3_pooling == "cs_ippp":
            self.cs_ippp.train(mode)
        if self.pocket_peft_method == "head_only":
            self.pocket_project.train(mode)
        else:
            self.pocket_project.eval()
        if self.pocket_peft_method == "lora_top2":
            for layer_idx in (13, 14):
                self.pocket_model.encoder.layers[layer_idx].self_attn.in_proj.train(mode)
        elif self.pocket_peft_method == "prefix_top2":
            for layer_idx in (13, 14):
                self.pocket_model.encoder.layers[layer_idx].self_attn.train(mode)
        elif self.pocket_peft_method == "adapter_top2_b32":
            self.pocket_model.encoder.adapters.train(mode)
        elif self.pocket_peft_method == "unfreeze_last1":
            self.pocket_model.encoder.layers[14].train(mode)
        elif self.pocket_peft_method == "layernorm_only":
            for module in self.pocket_model.encoder.modules():
                if isinstance(module, (nn.LayerNorm, UnicoreLayerNorm)):
                    module.train(mode)
        elif self.pocket_peft_method == "full_ft":
            self.pocket_model.train(mode)
        if self.protein_peft_method == "layernorm_only":
            for module in self.protein_model.esm.modules():
                if isinstance(module, nn.LayerNorm):
                    module.train(mode)
        if self.args.p3_pooling == "gated_attention":
            self.pocket_attention_v.train(mode)
            self.pocket_attention_u.train(mode)
            self.pocket_attention_w.train(mode)

    def _enforce_p3_multibranch_peft_modes(self, mode):
        if not self._p3_multibranch_peft_configured:
            return
        self.mol_model.eval()
        self.mol_project.eval()
        self.pocket_model.eval()
        self.pocket_project.eval()
        self.protein_model.eval()
        self.protein_project.eval()
        if self._p3_multibranch_train_aggregation:
            self.pocket_set_mlp.train(mode)
        else:
            self.pocket_set_mlp.eval()
        if self.args.p3_pooling == "cs_ippp":
            if self._p3_multibranch_train_aggregation:
                self.cs_ippp.train(mode)
            else:
                self.cs_ippp.eval()

        if "ligand" in self._p3_multibranch_train_branches:
            if self.ligand_peft_method == "head_only":
                self.mol_project.train(mode)
            elif self.ligand_peft_method == "lora_top2":
                for layer_idx in (13, 14):
                    self.mol_model.encoder.layers[layer_idx].self_attn.in_proj.train(mode)
            elif self.ligand_peft_method == "prefix_top2":
                for layer_idx in (13, 14):
                    self.mol_model.encoder.layers[layer_idx].self_attn.train(mode)
            elif self.ligand_peft_method == "adapter_top2_b32":
                self.mol_model.encoder.adapters.train(mode)
            elif self.ligand_peft_method == "layernorm_only":
                for module in self.mol_model.encoder.modules():
                    if isinstance(module, (nn.LayerNorm, UnicoreLayerNorm)):
                        module.train(mode)

        if "pocket" in self._p3_multibranch_train_branches:
            if self.pocket_peft_method == "head_only":
                self.pocket_project.train(mode)
            elif self.pocket_peft_method == "lora_top2":
                for layer_idx in (13, 14):
                    self.pocket_model.encoder.layers[layer_idx].self_attn.in_proj.train(mode)
            elif self.pocket_peft_method == "prefix_top2":
                for layer_idx in (13, 14):
                    self.pocket_model.encoder.layers[layer_idx].self_attn.train(mode)
            elif self.pocket_peft_method == "adapter_top2_b32":
                self.pocket_model.encoder.adapters.train(mode)
            elif self.pocket_peft_method == "layernorm_only":
                for module in self.pocket_model.encoder.modules():
                    if isinstance(module, (nn.LayerNorm, UnicoreLayerNorm)):
                        module.train(mode)

        if "sequence" in self._p3_multibranch_train_branches:
            if self.protein_peft_method == "head_only":
                self.protein_project.train(mode)
            elif self.protein_peft_method == "lora_top2":
                for layer_idx in (10, 11):
                    attention = self.protein_model.esm.encoder.layer[layer_idx].attention.self
                    attention.query.train(mode)
                    attention.value.train(mode)
            elif self.protein_peft_method == "prefix_top2":
                for layer_idx in (10, 11):
                    self.protein_model.esm.encoder.layer[layer_idx].attention.self.train(mode)
            elif self.protein_peft_method == "adapter_top2_b32":
                self.protein_adapters.train(mode)
            elif self.protein_peft_method == "layernorm_only":
                for module in self.protein_model.esm.modules():
                    if isinstance(module, nn.LayerNorm):
                        module.train(mode)

    # Reapply branch-specific modes after changing the global training mode.
    def train(self, mode=True):
        super().train(mode)
        self._enforce_ligand_peft_modes(mode)
        self._enforce_pocket_peft_modes(mode)
        self._enforce_protein_peft_modes(mode)
        self._enforce_p3_aggregation_modes(mode)
        self._enforce_p3_joint_peft_modes(mode)
        self._enforce_p3_multibranch_peft_modes(mode)
        return self

    def set_num_updates(self, num_updates):
        self._num_updates = num_updates

    def get_num_updates(self):
        return getattr(self, "_num_updates", 0)

    def mol_forward(self, mol_src_tokens, mol_src_distance, mol_src_edge_type, **kwargs):
        def encode_molecule():
            mol_padding_mask = mol_src_tokens.eq(self.mol_model.padding_idx)
            mol_x = self.mol_model.embed_tokens(mol_src_tokens)
            mol_graph_attn_bias = self.get_dist_features(mol_src_distance, mol_src_edge_type, "mol")
            return self.mol_model.encoder(
                mol_x, padding_mask=mol_padding_mask, attn_mask=mol_graph_attn_bias
            )

        if self._p3_multibranch_peft_configured and (
            "ligand" not in self._p3_multibranch_train_branches
            or self.ligand_peft_method == "head_only"
        ):
            with torch.no_grad():
                mol_outputs = encode_molecule()
        elif (
            self._pocket_peft_configured
            or self._protein_peft_configured
            or self._p3_aggregation_only_configured
            or self._p3_joint_peft_configured
        ):
            with torch.no_grad():
                mol_outputs = encode_molecule()
        elif self._ligand_peft_configured and self.ligand_peft_method == "head_only":
            with torch.no_grad():
                mol_outputs = encode_molecule()
        else:
            mol_outputs = encode_molecule()
        mol_rep_eu = mol_outputs[0][:, 0, :]  # [B_m, hidden]
        u_mol = self.mol_project(mol_rep_eu)  # [B_m, 128]
        u_mol = u_mol * self.mol_alpha.exp()  # exp(alpha)
        with torch.autocast(u_mol.device.type, dtype=torch.float32):
            h_mol = exp_map0(u_mol, self.curv.exp())  # [B_m, hyp_dim+1]
        return h_mol

    def pocket_forward(
        self, pocket_src_tokens, pocket_src_distance, pocket_src_edge_type, **kwargs
    ):
        def encode_pocket_backbone():
            poc_padding_mask = pocket_src_tokens.eq(self.pocket_model.padding_idx)
            poc_x = self.pocket_model.embed_tokens(pocket_src_tokens)
            poc_graph_attn_bias = self.get_dist_features(
                pocket_src_distance, pocket_src_edge_type, "pocket"
            )
            return self.pocket_model.encoder(
                poc_x, padding_mask=poc_padding_mask, attn_mask=poc_graph_attn_bias
            )

        if self._pocket_peft_configured and self.pocket_peft_method == "head_only":
            with torch.no_grad():
                poc_outputs = encode_pocket_backbone()
        elif self._ligand_peft_configured:
            with torch.no_grad():
                poc_outputs = encode_pocket_backbone()
        else:
            poc_outputs = encode_pocket_backbone()

        def project_pocket():
            poc_rep_eu = poc_outputs[0][:, 0, :]
            u_poc = self.pocket_project(poc_rep_eu)
            u_poc = u_poc * self.pocket_alpha.exp()
            with torch.autocast(u_poc.device.type, dtype=torch.float32):
                return exp_map0(u_poc, self.curv.exp())

        if self._ligand_peft_configured:
            with torch.no_grad():
                h_poc = project_pocket()
        else:
            h_poc = project_pocket()
        return h_poc

    def pool_pocket_bags(self, pocket_features, pocket_bag_sizes):
        """Pool each ragged pocket bag with the configured set aggregator."""
        if pocket_features.dim() != 2:
            raise ValueError("pocket_features must have shape [num_pockets, dim]")
        sizes = [int(value) for value in pocket_bag_sizes.detach().cpu().tolist()]
        if not sizes or any(size <= 0 for size in sizes):
            raise ValueError("every P3 pocket bag must contain at least one pocket")
        if sum(sizes) != pocket_features.size(0):
            raise ValueError(
                "sum(pocket_bag_sizes)={} but encoded pocket count={}".format(
                    sum(sizes), pocket_features.size(0)
                )
            )
        pooled = []
        for bag in torch.split(pocket_features, sizes):
            if self.args.p3_pooling == "max":
                pooled.append(bag.max(dim=0).values)
            elif self.args.p3_pooling == "mean":
                pooled.append(bag.mean(dim=0))
            elif self.args.p3_pooling == "cs_ippp":
                pooled.append(self.cs_ippp(bag))
            elif self.args.p3_pooling == "adaptive_max_mean":
                mix = self.p3_max_mean_lambda()
                max_pooled = bag.max(dim=0).values
                mean_pooled = bag.mean(dim=0)
                pooled.append(mix * max_pooled + (1.0 - mix) * mean_pooled)
            elif self.args.p3_pooling == "gated_attention":
                gate = torch.tanh(self.pocket_attention_v(bag))
                gate = gate * torch.sigmoid(self.pocket_attention_u(bag))
                weights = torch.softmax(self.pocket_attention_w(gate).squeeze(-1), dim=0)
                pooled.append((weights.unsqueeze(-1) * bag).sum(dim=0))
            else:
                raise ValueError("unknown P3 pooling: {}".format(self.args.p3_pooling))
        return torch.stack(pooled, dim=0)

    def pocket_set_features_forward(
        self, pocket_src_tokens, pocket_src_distance, pocket_src_edge_type, **kwargs
    ):
        """Encode every candidate pocket without combining bag instances."""

        def encode_backbone(start, end):
            tokens = pocket_src_tokens[start:end]
            distances = pocket_src_distance[start:end]
            edge_types = pocket_src_edge_type[start:end]
            poc_padding_mask = tokens.eq(self.pocket_model.padding_idx)
            poc_x = self.pocket_model.embed_tokens(tokens)
            poc_graph_attn_bias = self.get_dist_features(distances, edge_types, "pocket")

            def encoder_hidden(x, padding_mask, attention_mask):
                return self.pocket_model.encoder(
                    x,
                    padding_mask=padding_mask,
                    attn_mask=attention_mask.clone(),
                )[0]

            use_checkpointing = (
                bool(getattr(self.args, "p3_pocket_gradient_checkpointing", False))
                and self.training
                and self._p3_multibranch_peft_configured
                and "pocket" in self._p3_multibranch_train_branches
            )
            if use_checkpointing:
                hidden = checkpoint(
                    encoder_hidden,
                    poc_x,
                    poc_padding_mask,
                    poc_graph_attn_bias,
                    use_reentrant=False,
                )
            else:
                hidden = encoder_hidden(poc_x, poc_padding_mask, poc_graph_attn_bias)
            return hidden[:, 0, :]

        pocket_count = pocket_src_tokens.size(0)
        chunk_size = int(getattr(self.args, "p3_pocket_encode_chunk_size", 0))
        if chunk_size <= 0:
            chunk_size = pocket_count
        chunks = []
        for start in range(0, pocket_count, chunk_size):
            end = min(start + chunk_size, pocket_count)
            if (
                self._p3_multibranch_peft_configured
                and "pocket" not in self._p3_multibranch_train_branches
            ):
                with torch.no_grad():
                    chunks.append(self.pocket_project(encode_backbone(start, end)))
            elif self._p3_multibranch_peft_configured and self.pocket_peft_method == "head_only":
                with torch.no_grad():
                    backbone_features = encode_backbone(start, end)
                chunks.append(self.pocket_project(backbone_features))
            elif self._p3_aggregation_only_configured:
                with torch.no_grad():
                    chunks.append(self.pocket_project(encode_backbone(start, end)))
            elif self._p3_joint_peft_configured and self.pocket_peft_method == "none":
                with torch.no_grad():
                    chunks.append(self.pocket_project(encode_backbone(start, end)))
            elif self._p3_joint_peft_configured and self.pocket_peft_method == "head_only":
                with torch.no_grad():
                    backbone_features = encode_backbone(start, end)
                chunks.append(self.pocket_project(backbone_features))
            else:
                chunks.append(self.pocket_project(encode_backbone(start, end)))
        return torch.cat(chunks, dim=0)

    def score_pocket_ligands(self, pocket_features, h_mol, return_weights=False):
        """Apply the residual MLP per pocket, then aggregate scalar ligand scores."""
        if pocket_features.ndim != 2 or pocket_features.size(1) != 128:
            raise ValueError("pocket_features must have shape [num_pockets, 128]")
        if h_mol.ndim != 2 or h_mol.size(1) != 128:
            raise ValueError("h_mol must have shape [num_ligands, 128]")
        # P3 evaluation caches encoder outputs as NumPy float32 arrays, while
        # ``unimol/test.py --fp16`` converts the model parameters to float16.
        # Restore cached tensors in the scorer's dtype before the residual MLP
        # and matrix product.  Training inputs already have this dtype, so this
        # is a no-op on the training path.
        parameter_dtype = self.pocket_alpha.dtype
        if getattr(self.args, "p3_aggregation_mlp", False):
            parameter_dtype = next(self.pocket_set_mlp.parameters()).dtype
        pocket_features = pocket_features.to(dtype=parameter_dtype)
        h_mol = h_mol.to(dtype=parameter_dtype)
        corrected = pocket_features
        if getattr(self.args, "p3_aggregation_mlp", False):
            corrected = corrected + self.pocket_set_mlp(corrected)
        u_poc = corrected * self.pocket_alpha.exp()
        with torch.autocast(u_poc.device.type, dtype=torch.float32):
            h_pockets = exp_map0(u_poc, self.curv.exp())
            raw_scores = torch.matmul(h_pockets, h_mol.T)
        return self.cs_ippp.score_ligands(
            pocket_features, raw_scores, return_weights=return_weights
        )

    def pocket_ligand_score_forward(
        self,
        pocket_src_tokens,
        pocket_src_distance,
        pocket_src_edge_type,
        pocket_bag_sizes,
        h_mol,
        return_weights=False,
        **kwargs,
    ):
        """Return a target-by-ligand matrix from score-level bag aggregation."""
        pocket_features = self.pocket_set_features_forward(
            pocket_src_tokens=pocket_src_tokens,
            pocket_src_distance=pocket_src_distance,
            pocket_src_edge_type=pocket_src_edge_type,
        )
        sizes = [int(value) for value in pocket_bag_sizes.detach().cpu().tolist()]
        if not sizes or any(size <= 0 for size in sizes):
            raise ValueError("every P3 pocket bag must contain at least one pocket")
        if sum(sizes) != pocket_features.size(0):
            raise ValueError("pocket bag sizes do not match encoded pocket count")
        scores = []
        weights = []
        for bag in torch.split(pocket_features, sizes):
            result = self.score_pocket_ligands(bag, h_mol, return_weights=return_weights)
            if return_weights:
                bag_scores, bag_weights = result
                scores.append(bag_scores)
                weights.append(bag_weights)
            else:
                scores.append(result)
        stacked = torch.stack(scores, dim=0)
        return (stacked, weights) if return_weights else stacked

    def pocket_set_forward(
        self,
        pocket_src_tokens,
        pocket_src_distance,
        pocket_src_edge_type,
        pocket_bag_sizes,
        **kwargs,
    ):
        """Shared pocket encoder -> set pooling -> residual MLP -> hyperbolic map."""
        pocket_features = self.pocket_set_features_forward(
            pocket_src_tokens=pocket_src_tokens,
            pocket_src_distance=pocket_src_distance,
            pocket_src_edge_type=pocket_src_edge_type,
        )
        pooled = self.pool_pocket_bags(pocket_features, pocket_bag_sizes)
        if getattr(self.args, "p3_aggregation_mlp", False):
            pooled = pooled + self.pocket_set_mlp(pooled)
        u_poc = pooled * self.pocket_alpha.exp()
        with torch.autocast(u_poc.device.type, dtype=torch.float32):
            return exp_map0(u_poc, self.curv.exp())

    def protein_forward(self, protein_sequences, **kwargs):
        inputs = self.tokenizer(
            protein_sequences,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=512,
        )
        device = self.curv.device
        self.protein_model.to(device)
        for k, v in inputs.items():
            inputs[k] = v.to(device)

        if self._p3_multibranch_peft_configured and (
            "sequence" not in self._p3_multibranch_train_branches
            or self.protein_peft_method == "head_only"
        ):
            with torch.no_grad():
                prot_outputs = self.protein_model(**inputs, output_hidden_states=True)
        elif (
            self._ligand_peft_configured
            or self._p3_aggregation_only_configured
            or (self._p3_joint_peft_configured and self.protein_peft_method == "none")
        ):
            with torch.no_grad():
                prot_outputs = self.protein_model(**inputs, output_hidden_states=True)
        elif self._protein_peft_configured and self.protein_peft_method == "head_only":
            with torch.no_grad():
                prot_outputs = self.protein_model(**inputs, output_hidden_states=True)
        else:
            prot_outputs = self.protein_model(**inputs, output_hidden_states=True)
        prot_hidden_states = prot_outputs.hidden_states[-1]
        prot_rep_eu = prot_hidden_states[:, 0, :]
        u_prot = self.protein_project(prot_rep_eu)
        u_prot = u_prot * self.protein_alpha.exp()
        with torch.autocast(u_prot.device.type, dtype=torch.float32):
            h_prot = exp_map0(u_prot, self.curv.exp())
        return h_prot

    def protein_mol_forward(
        self, mol_src_tokens, mol_src_distance, mol_src_edge_type, protein_sequences, **kwargs
    ):
        """Strict P2 path; pocket tensors and the pocket encoder are never used."""
        self.mol_alpha.data = torch.clamp(self.mol_alpha.data, max=0.0)
        self.protein_alpha.data = torch.clamp(self.protein_alpha.data, max=0.0)
        self.curv.data = torch.clamp(self.curv.data, **self._curv_minmax)
        if self._protein_peft_configured:
            with torch.no_grad():
                h_mol = self.mol_forward(
                    mol_src_tokens=mol_src_tokens,
                    mol_src_distance=mol_src_distance,
                    mol_src_edge_type=mol_src_edge_type,
                )
        else:
            h_mol = self.mol_forward(
                mol_src_tokens=mol_src_tokens,
                mol_src_distance=mol_src_distance,
                mol_src_edge_type=mol_src_edge_type,
            )
        h_prot = self.protein_forward(protein_sequences=protein_sequences)
        return h_prot, h_mol


@register_model_architecture("three_hybrid_model", "three_hybrid_model")
def three_hybrid_architecture(args):

    parser = argparse.ArgumentParser()
    args.mol = parser.parse_args([])
    args.pocket = parser.parse_args([])

    args.mol.encoder_layers = getattr(args, "mol_encoder_layers", 15)
    args.mol.encoder_embed_dim = getattr(args, "mol_encoder_embed_dim", 512)
    args.mol.encoder_ffn_embed_dim = getattr(args, "mol_encoder_ffn_embed_dim", 2048)
    args.mol.encoder_attention_heads = getattr(args, "mol_encoder_attention_heads", 64)
    args.mol.dropout = getattr(args, "mol_dropout", 0.1)
    args.mol.emb_dropout = getattr(args, "mol_emb_dropout", 0.1)
    args.mol.attention_dropout = getattr(args, "mol_attention_dropout", 0.1)
    args.mol.activation_dropout = getattr(args, "mol_activation_dropout", 0.0)
    args.mol.pooler_dropout = getattr(args, "mol_pooler_dropout", 0.0)
    args.mol.max_seq_len = getattr(args, "mol_max_seq_len", 512)
    args.mol.activation_fn = getattr(args, "mol_activation_fn", "gelu")
    args.mol.pooler_activation_fn = getattr(args, "mol_pooler_activation_fn", "tanh")
    args.mol.post_ln = getattr(args, "mol_post_ln", False)
    args.mol.masked_token_loss = -1.0
    args.mol.masked_coord_loss = -1.0
    args.mol.masked_dist_loss = -1.0
    args.mol.x_norm_loss = -1.0
    args.mol.delta_pair_repr_norm_loss = -1.0
    args.mol.adapter_layers = (13, 14) if args.ligand_peft_method == "adapter_top2_b32" else ()
    args.mol.adapter_bottleneck_dim = args.ligand_adapter_bottleneck
    args.mol.adapter_dropout = args.ligand_adapter_dropout

    args.pocket.encoder_layers = getattr(args, "pocket_encoder_layers", 15)
    args.pocket.encoder_embed_dim = getattr(args, "pocket_encoder_embed_dim", 512)
    args.pocket.encoder_ffn_embed_dim = getattr(args, "pocket_encoder_ffn_embed_dim", 2048)
    args.pocket.encoder_attention_heads = getattr(args, "pocket_encoder_attention_heads", 64)
    args.pocket.dropout = getattr(args, "pocket_dropout", 0.1)
    args.pocket.emb_dropout = getattr(args, "pocket_emb_dropout", 0.1)
    args.pocket.attention_dropout = getattr(args, "pocket_attention_dropout", 0.1)
    args.pocket.activation_dropout = getattr(args, "pocket_activation_dropout", 0.0)
    args.pocket.pooler_dropout = getattr(args, "pocket_pooler_dropout", 0.0)
    args.pocket.max_seq_len = getattr(args, "pocket_max_seq_len", 512)
    args.pocket.activation_fn = getattr(args, "pocket_activation_fn", "gelu")
    args.pocket.pooler_activation_fn = getattr(args, "pocket_pooler_activation_fn", "tanh")
    args.pocket.post_ln = getattr(args, "pocket_post_ln", False)
    args.pocket.masked_token_loss = -1.0
    args.pocket.masked_coord_loss = -1.0
    args.pocket.masked_dist_loss = -1.0
    args.pocket.x_norm_loss = -1.0
    args.pocket.delta_pair_repr_norm_loss = -1.0
    args.pocket.adapter_layers = (13, 14) if args.pocket_peft_method == "adapter_top2_b32" else ()
    args.pocket.adapter_bottleneck_dim = args.pocket_adapter_bottleneck
    args.pocket.adapter_dropout = args.pocket_adapter_dropout
    args.curv_init = getattr(args, "curv_init", 1.0)
    args.learn_curv = getattr(args, "learn_curv", False)
    args.hbce_bounds = getattr(args, "hbce_bounds", [5.0, 7.0, 9.0])
    args.chl_r0 = getattr(args, "chl_r0", 0.5)
    args.chl_dr = getattr(args, "chl_dr", 0.5)
    args.chl_eta0 = getattr(args, "chl_eta0", 0.7)
    args.chl_deta = getattr(args, "chl_deta", 0.2)
    args.lambda_rad = getattr(args, "lambda_rad", 0.5)
    args.lambda_ang = getattr(args, "lambda_ang", 0.5)
    args.gamma_chl = getattr(args, "gamma_chl", 0.1)
    base_architecture(args)
