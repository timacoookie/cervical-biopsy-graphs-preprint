# Data and model access

Figure 2A uses the result table distributed here. The CPU prediction example supplies synthetic window features and fixed demonstration weights. The inputs below are for work with actual slides.

## Slide images and annotations

| Input | Source and use |
| --- | --- |
| H&E whole-slide images, diagnostic annotations and split index | Mohammadi et al. deposited the iCAIRD cervical biopsy slides in Philips iSyntax format. Use the slide filenames and split assignments from the deposit. [Zenodo record](https://doi.org/10.5281/zenodo.10276838) |
| HALO nuclear object measurements | Use the object exports from Um et al. to prepare development windows and nuclear graphs. At prediction time the slide model takes H&E alone. [BioImage Archive S-BIAD1168](https://doi.org/10.6019/S-BIAD1168) |

Both deposits identify CC BY 4.0 as their license. Credit the respective creators when reusing their data. The development pipeline reads iSyntax with pyisyntax 0.1.7, a Python interface to libisyntax. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [pyisyntax 0.1.7](https://pypi.org/project/pyisyntax/0.1.7/) · [Data preparation](data.md)

## Pretrained models

| Component | Files and access |
| --- | --- |
| GrandQC | For window artifact QC use `GrandQC_MPP1.pth` from the GrandQC authors, who specify academic research and noncommercial use. Tissue contour generation uses a separate file, `GrandQC/GrandQC_tissue_seg_jit.pt`, distributed by the LazySlide team. The GrandQC code repository carries CC BY-NC-SA 4.0. [Artifact weights](https://zenodo.org/records/14041538) · [Tissue model](https://huggingface.co/RendeiroLab/LazySlide-models/commit/7e7637c5df075b0c00cebf4ae684e31c1a8388d8) · [GrandQC code license](https://github.com/cpath-ukk/grandqc/blob/main/LICENSE) |
| Phikon-v2 | Obtain the Owkin encoder at revision `2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd`. The model card links Owkin's noncommercial license. [Phikon-v2 model card and terms](https://huggingface.co/owkin/phikon-v2/blob/2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd/README.md) |
| Original UNI | Obtain individual access from Mahmood Lab on Hugging Face and use revision `b55a5ec6cade1a39edfe6534189a9b8ca7a022f0`. The access terms specify CC BY-NC-ND 4.0, noncommercial academic use and individual registration. They prohibit redistributing the model and require prior approval for commercial use of derivatives, including models trained on UNI outputs. [Original UNI model card and access terms](https://huggingface.co/MahmoodLab/UNI/blob/b55a5ec6cade1a39edfe6534189a9b8ca7a022f0/README.md) |

## Study checkpoints and reader records

Reproducing an individual study prediction requires the selected CLAM head, the adapter for the chosen representation when applicable, and the original window inputs. The repository records the head and adapter identifiers and checksums. The selected checkpoint files are external study inputs with no public download identified. The TEST masks and accepted-window coordinates are packaged as a separate release asset. The predictions asset provides the saved four-class outputs for all 96 fits. The slide guide gives the expected files and directory layout. [Checkpoint registry](../configs/slide_checkpoints_v6.json) · [Slide inputs](test-inputs.md) · [TEST masks and windows](test-release-assets.md) · [TEST predictions](test-predictions.md)

The atlas includes deidentified field ratings, illustrated final contours, contour labels and whole-slide map comments. Four CSVs pair English translations of the pathologist’s notes with the Russian originals. The source WSI, raw QuPath session and original blinding key are outside this repository. The aggregate tables report paired frequencies and attention overlap with the final contours. [Atlas and individual tables](../supplement/pathologist_review/README.md) · [Paired field counts](../supplement/reader/reader_paired_counts.csv) · [Model summaries](../supplement/reader/reader_model_summary.csv) · [Pathologist review](analysis.md#pathologist-review)
