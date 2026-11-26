# Pathologist review of 24 cervical biopsy slides

A practicing pathologist reviewed 24 test slides from the iCAIRD cervical biopsy collection. This atlas accompanies Figure 5 and Sections 3.4 and S4.3 of the preprint. Each case brings together the original H&E slide overview, the regions outlined by the pathologist, the fields selected for review and the pathologist’s comments.

- [Open the interactive atlas](https://timacoookie.github.io/cervical-biopsy-graphs-preprint/supplement/pathologist_review/atlas.html) to explore the outlined regions, reviewed fields and attention maps.
- [Download the atlas PDF](https://github.com/timacoookie/cervical-biopsy-graphs-preprint/releases/download/v9.8.7/atlas_24.pdf) for one print-ready page per slide, with full-resolution atlas crops.
- [Download the standalone HTML](https://github.com/timacoookie/cervical-biopsy-graphs-preprint/releases/download/v9.8.7/atlas.html) to use the interactive atlas offline. Open the downloaded file in a browser.

[Case 20 in Figure 5B](https://timacoookie.github.io/cervical-biopsy-graphs-preprint/supplement/pathologist_review/atlas.html#case_020) shows the model-selected and random fields from the same slide. Select a field to see its H&E image, rating and any note the pathologist wrote.

## What the pathologist reviewed

The pathologist knew each slide’s reference diagnosis. On H&E, the pathologist outlined examples of tissue considered informative. The 53 final contours carry 52 written labels. The pathologist could refine the outlines during review, so the atlas shows the final boundaries.

Before seeing a whole-slide attention map, the pathologist assessed 77 distinct fields presented in shuffled order. The selection source was concealed. Six models contributed 53 unique top-ranked fields, and 24 fields were randomly selected, one per slide. The pathologist rated whether each field showed features of the known diagnosis. The responses were **yes**, **no** or **insufficient**. A field selected by several models has one rating. Written notes accompany 76 of the 77 ratings.

After rating the fields, the pathologist viewed one reference-class attention map per slide, from UNI M4–TransformerConv at classifier seed 20260426. The pathologist wrote one further comment on each map. For this model, the pathologist recognized features of the reference diagnosis in 17 of its 24 selected fields and in 11 of the 24 paired random fields.

## Case and field records

The atlas presents English translations of the pathologist’s notes. The CSV files pair each translation (`_en`) with the original Russian wording (`_ru`). Empty comment or contour-label cells mean that the pathologist left no written note for that item. In the reviewed-fields table, `top_for_models` is empty for random controls. Each case heading lists the public iCAIRD TEST slide ID so that the original scan can be found in the dataset index. Case numbers are shared across the atlas and tables. Contour and field numbers are local to each case.

| Table | Unit and contents |
| --- | --- |
| [Public TEST slide identifiers](tables/test_slide_identifiers.csv) | One case per row, with the filename stem of its original iCAIRD slide. [Identifier guide](SLIDE_IDENTIFIERS.md) |
| [Contour labels](tables/contour_labels.csv) | One final contour per row, keyed by case and contour. Each note describes that region. |
| [Reviewed fields](tables/reviewed_fields.csv) | One field per row, keyed by case and field. Includes the selection source, selecting models, rating and comment before map viewing. |
| [Paired fields](tables/paired_fields.csv) | One slide per row. The highest-ranked field from the displayed model is paired with the random field from that slide. |
| [Whole-slide map comments](tables/slide_map_comments.csv) | One comment per slide, recorded after the pathologist saw the displayed model’s attention map. |

The 24 tissue locators and 53 enlarged regions use registered crops from the original whole-slide images. Each close-up shows the same contour as its numbered outline on the tissue locator. The outline follows the boundary recorded by the pathologist.

All 77 reviewed H&E fields are embedded as RGB PNGs in the offline HTML, alongside their ratings and positions on the 24 slide overviews. Each field covers 112 × 112 µm, sampled at 0.25 µm per pixel from a 448 × 448 level-zero rectangle in its original orientation. The HTML records SHA-256 checksums for the PNG bytes and the decoded row-major RGB pixels of each field. In Figure 5B, Case 20 field F01 is the random field (insufficient evidence) and F02 is the model-selected field (yes).

The image receipts list the source crop bounds and SHA-256 checksums for the [53 outlined regions](roi_views.json) and [24 tissue locators](locator_views.json). The [field checksum table](decoded_rgb.csv) uses the original extraction filenames to identify the 77 PNGs embedded in the HTML.

## Image credits

The H&E images come from *Cervical whole slide images and annotations for automated reporting of cervical biopsies using artificial intelligence* by Mahnaz Mohammadi, Christina Fell, David Morrison, Sheeba Syed, Prakash Konanahalli, Sarah Bell, Gareth Bryson, David Harrison, David Harris-Birtill and Clare Orange (2023). The atlas uses downsampled overviews and cropped fields and adds the review contours, field markers and model attention overlays. [Dataset record](https://doi.org/10.5281/zenodo.10276838) · [Image licence, CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
