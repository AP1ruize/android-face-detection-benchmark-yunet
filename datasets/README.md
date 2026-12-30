# Public evaluation data

Keep all downloads in the ignored `data/` tree. The repository contains independent evaluation code and aggregate results. No source images, annotations, calibrated models or raw predictions are distributed. The code license does not cover the datasets. Review each provider's current terms before obtaining or using data.

## WIDER FACE validation

Use [WIDER FACE](http://shuoyang1213.me/WIDERFACE/) by Shuo Yang, Ping Luo, Chen Change Loy and Xiaoou Tang, *WIDER FACE: A Face Detection Benchmark*, CVPR 2016. The [CUHK dataset card](https://huggingface.co/datasets/CUHK-CSE/wider_face) specifies [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). This independent benchmark uses WIDER only for noncommercial evaluation. No calibration or training uses WIDER images.

Place [WIDER_val.zip](https://huggingface.co/datasets/CUHK-CSE/wider_face/blob/main/data/WIDER_val.zip) and the official [evaluation archive](http://shuoyang1213.me/WIDERFACE/support/eval_script/eval_tools.zip) in `data/wider/`. Verify against the reference hashes below. The scorer reads the four MAT files directly. Do not execute downloaded scripts. The separate split ZIP is optional.

## Open Images V7 validation

See the [Google V7 download page](https://storage.googleapis.com/openimages/web/download_v7.html) and [license notes](https://storage.googleapis.com/openimages/web/factsfigures_v7.html#licenses). Google LLC licenses the annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Image copyrights belong to their respective creators. Images are listed under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), subject to individual verification. Google does not warrant each image license. This benchmark does not establish commercial clearance or publicity and privacy permissions. Keep source IDs and provider attribution records locally. See Kuznetsova et al., *The Open Images Dataset V4*, IJCV 2020.

Save these unmodified files to `data/oi/`. The V7 download page references the v5 validation annotation URLs.

| Local file | Source |
| --- | --- |
| v7classes.csv | [Boxable classes](https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv) |
| boxes.csv | [Validation boxes](https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv) |
| labels.csv | [Human-verified labels](https://storage.googleapis.com/openimages/v5/validation-annotations-human-imagelabels-boxable.csv) |

From the repository root after installing requirements and preparing the [desktop models](../docs/desktop.md), run the following commands. The image downloader reads the [CVDF validation bucket](https://github.com/cvdfoundation/open-images-dataset). Use one downloader per ledger. The byte limit below applies to the JPEG requests alone. HEAD sizes are reserved before each GET, including retries. HTTP overhead, tools and other downloads are outside this limit.

```sh
python datasets/openimages.py --data data/oi --seed 42
python tools/fetch_openimages.py --budget-bytes 850000000 --workers 16
python tools/quantize_static.py models/yunet-dynamic.onnx models/oi-int8.onnx --calibration-dir data/oi/calibration --width 320 --height 320
```

For an existing local image set, run `python tools/fetch_openimages.py --offline` to verify the cached JPEGs and bootstrap a missing fingerprint manifest without any network access. Missing or invalid images cause the command to fail. Existing selection and fingerprint records are never replaced if their contents differ; use new output paths for a different selection or changed images. Legacy selections without a fingerprint manifest can be bootstrapped from the currently cached images; this establishes a baseline but cannot prove their earlier contents.

The downloader records the selected IDs, splits and source-image SHA-256 hashes in `data/oi/calibration-fingerprints.json`. Before quantizing the default Open Images calibration directory, the quantizer verifies this record against `selected.json`, all source images and the exact calibration directory contents, including JPG, JPEG, PNG and BMP files. Any changed, missing or extra image, or an identical digest across evaluation and calibration, stops quantization. Keep these local files together. The output model must not already exist. For a different Open Images directory, pass `--calibration-manifest`, `--selected` and `--source-images` explicitly; other custom calibration directories can be used without a manifest and are not checked for evaluation separation.

The manifest uses SHA-256 ordering within strata. The 200 calibration images comprise 100 positive and 100 negative examples. The 1,300 evaluation images are separate by ID and exact file digest. No near-duplicate or subject-level disjointness is claimed. Unlike the public release's default full validation split, these are custom stratified samples. Images are never selected using detector predictions.

Positive images require a human-verified face label and valid boxes. Images with group-of or depiction face boxes are excluded. A multi-face image has at least two individually boxed faces. Small singles have both normalized box dimensions at most 0.10. Other single-face images form the ordinary group. The selection contains 250 ordinary, 150 multi-face and 100 small single-face images, totaling 845 reference boxes.

Negatives require an explicit human-verified zero for Human face and no face boxes. These labels can still contain errors. The negative strata contain 200 animal, 27 building or street object, 63 transport, 150 plant or nature, 200 other and 160 additional verified negatives. The last group covers shortages of 123 and 37 in the built-environment and transport strata. Tags use the fixed priority in openimages.py and describe objects, not a scene classification.

## Input fingerprints

SHA-256 values below identify the exact files used for this experiment.

```text
f9efbd09f28c5d2d884be8c0eaef3967158c866a593fc36ab0413e4b2a58a17a  WIDER_val.zip
1cf49c8243fa8a1632efe7f6aa09fd7a3994ac838c9008bdbc9dd1d547bb234a  eval_tools.zip
d5ff236d3cdbba36dac1ee6f7fdf9a26934205cbec5b933b0872722e2b6d3417  labels.csv
d8bbd59410af14835d7733165a7bb8a3f0213981b22dd5077b0b9f7878991ff2  boxes.csv
1839e0e7e84130ae281f7f67413768601b031581c0c42e7fc17527b8e2a99aa9  v7classes.csv
7980a4df3bed0660d40ad25326c994d9b62a1473b511b2df70610f45f61892bc  selected.json
6a69ed7bcc107ca3275837d3e213b1a1ac89d3f2950ae58dde76a40160fc9a9e  oi-int8.onnx
```
