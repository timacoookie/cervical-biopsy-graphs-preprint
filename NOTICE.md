# Code and data attribution

Albina Timchenko developed the study software for preparing iCAIRD slides and nuclear graphs, fitting the models, evaluating predictions and plotting the reported results. The supplementary tables and manuscript figures in the README report the study's analyses. The author has not specified a general reuse license for these contributions. Citation metadata is in [CITATION.cff](CITATION.cff).

## Figure 1 training fields and nuclear graphs

The H&E images and diagnostic annotations come from the iCAIRD collection deposited by Mahnaz Mohammadi and colleagues (2023). The HALO nuclear measurements come from the BioImage Archive dataset deposited by In Hwa Um and colleagues (S-BIAD1168, 2024). Both datasets are licensed under CC BY 4.0. For Figure 1A the study cropped four 112 × 112 µm training fields, drew the nuclear graphs on copies of those fields and added a scale bar. [H&E and annotations](https://doi.org/10.5281/zenodo.10276838) · [Nuclear measurements](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD1168) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## H&E images in the Figure 5 atlas

The original cervical biopsy H&E images are from the iCAIRD collection deposited by Mahnaz Mohammadi and colleagues under CC BY 4.0. The study produced downsampled slide overviews and 112 × 112 µm field crops and added contour outlines, field markers and attention overlays. The atlas presents the pathologist’s ratings and English translations of their written notes. Full image credits accompany the atlas. [iCAIRD image deposit](https://doi.org/10.5281/zenodo.10276838) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Atlas credits](supplement/pathologist_review/README.md#image-credits)

## CLAM

The slide models use CLAM-MB by Ming Y. Lu and colleagues, © Mahmood Lab. The study implementation in `src/icaird_slide/model.py` loads the upstream architecture from a separate checkout at commit `53e2409d4a8189c682c173382964a85f114f923c`. Its subclass adapts the forward and instance-loss calculations for this experiment, including the treatment of tied attention scores and small bags. The upstream source carries GNU GPL version 3. Mahmood Lab's accompanying README describes availability for noncommercial academic use. [CLAM paper](https://doi.org/10.1038/s41551-020-00682-w) · [Upstream terms at the study commit](https://github.com/mahmoodlab/CLAM/blob/53e2409d4a8189c682c173382964a85f114f923c/docs/README.md#license) · [Copy of the upstream license](LICENSES/CLAM-GPL-3.0.txt)

## Other external software and inputs

The study code calls pyisyntax to decode slides, LazySlide for tissue segmentation, Transformers and timm for the image encoders, and PyTorch Geometric for graph operators. Install these libraries separately. Data deposits, pretrained model credits and weight access terms are listed in [Data and model access](docs/access.md).
