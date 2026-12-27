# Third-party notices

**PyIQA (IQA-PyTorch)**, https://github.com/chaofengc/IQA-PyTorch. The FSIMc feature in `apr_lhsqi/features_extended.py` (functions `_meshgrid`, `_ifftshift`, `_logGabor`, `_phase_congruency` and `fsim_c`) is a NumPy adaptation of its file `fsim_arch.py`, which itself builds on PIQ, https://github.com/photosynthesis-team/piq. PyIQA is released under the PolyForm Noncommercial License 1.0.0 (https://polyformproject.org/licenses/noncommercial/1.0.0/) and, for some components, the NTU S-Lab License 1.0. The scores of the compared metrics in `data/scores/other_metrics_*.csv` were computed with PyIQA.

**VGG-16**. The deep features of v3 use the ImageNet weights distributed with torchvision. They are downloaded at first use and are not part of this repository.

**Image quality databases**. The subjective scores in `data/subjective_scores` were published with KADID-10k, LIVE, CSIQ, TID2013, PieAPP and PIPAL and belong to their owners, whose terms apply. The PieAPP dataset is available for non-commercial and educational purposes only.
