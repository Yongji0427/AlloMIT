# Sources and attribution

The model builds on [HypSeek](https://github.com/jianhuiwemi/HypSeek) by Wang et al. ([paper](https://doi.org/10.1609/aaai.v40i2.37086)), [Uni-Mol](https://github.com/dptech-corp/Uni-Mol) and [Uni-Core](https://github.com/dptech-corp/Uni-Core). The sequence model is [facebook/esm2_t12_35M_UR50D](https://huggingface.co/facebook/esm2_t12_35M_UR50D/tree/6fbf070e65b0b7291e7bbcd451118c216cff79d8).

The HypSeek checkpoint in this release comes from our own 50-epoch run with CASF validation. Epoch 45 was selected using validation BEDROC. The released initialization is distinct from the averaged checkpoints in the upstream examples. The [Uni-Mol pretrained models](https://huggingface.co/dptech/Uni-Mol-Models) and [ESM2](../licenses/ESM_LICENSE) are credited separately.

The entmax implementation adapts code from [deep-spin/entmax](https://github.com/deep-spin/entmax). Source notices are retained in the files. See the [entmax license](../licenses/ENTMAX_LICENSE), [Uni-Mol license](../licenses/UNIMOL_LICENSE) and [Uni-Core license](../third_party/uni-core/LICENSE). The [Uni-Core patch](../third_party/uni-core/disable-validation.patch) applies to the commit recorded in [VERSION.json](../third_party/uni-core/VERSION.json).

Training activities and allosteric annotations come from ASD2023 H2L. PocketAffDB defines the source overlap for tuning. Screening panels derive from DUD-E, DEKOIS 2.0 and LIT-PCBA via the [LigUnity collection](https://github.com/IDEA-XL/LigUnity) ([data license](https://github.com/IDEA-XL/LigUnity/blob/main/License)). UniProt, PDB and AlphaFold identifiers provide sequence and structural provenance. Candidate pockets were generated with fpocket. See the manuscript for target selection and the [data guide](data.md) for the split and evaluation protocol.

Upstream code, model checkpoints and datasets retain their respective terms. The software notices in this repository do not grant additional rights to third-party data or model weights.
