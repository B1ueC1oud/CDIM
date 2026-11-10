<div align="center">

## $\texttt{Bridging CLIP with DINO}$: Cross-Modal Information Maximization <br> for Online Test-Time Adaptation

**Official code for CDIM**, an online test-time adaptation (TTA) method that breaks the confirmation-bias loop in CLIP using a frozen DINOv2 backbone, gated information maximization, and online logit adjustment. Accepted at **NeurIPS 2026**.

[Taehoon Kim<sup>1</sup>](https://github.com/B1ueC1oud), [Wonjun Hwang<sup>1</sup>](https://scholar.google.com/citations?user=-I8AfBAAAAAJ&hl=ko), [Hyunsouk Cho<sup>2</sup>]()
<br>
<sup>1</sup> Korea University <sup>2</sup> Ajou University
<br>
NeurIPS 2026

✍🏻 [Paper](https://arxiv.org/abs/2611.04489) 🔗 [Project](https://b1uec1oud.github.io/CDIM/index.html)
</div>

<div class="columns is-centered has-text-centered" style="margin-top: 2rem;">
        <div class="column is-10-desktop is-full-mobile">
          <figure class="image">
                  <!-- static/images 폴더에 넣은 gif 파일명을 src에 입력하세요 -->
                  <img src="static/images/CDIM_method_gif.gif" alt="CDIM Demo Animation" style="border-radius: 10px; box-shadow: 0 4px 8px rgba(0,0,0,0.1); max-width: 100%; height: auto;">
                </figure>
                <!-- (선택) GIF 아래에 짧은 캡션을 넣고 싶다면 주석을 해제하세요 -->
                <!-- <p class="is-size-6 has-text-grey" style="margin-top: 10px;">Visualization of online test-time adaptation using CDIM</p> -->
            </div>
          </div>

## Abstract 
Vision-language models such as CLIP enable zero-shot classification from arbitrary class names, but under test-time corruptions, their visual encoder projects distorted features onto incorrect textual anchors with high confidence: a phenomenon we term modality bias. Standard entropy minimization reinforces these overconfident errors, which creates a confirmation-bias loop and collapses the predicted label distribution. We propose an online test-time adaptation (TTA) method that breaks this loop at three levels. At the representation level, a frozen self-supervised backbone (e.g., DINOv2) is combined with CLIP through a cross-covariance logit ensemble. CLIP text prototypes are projected into the feature space of this text-free backbone, so the self-supervised branch classifies native image features and is less affected by the text bias of CLIP. At the optimization level, a gated test-time information-maximization objective pairs per-sample sharpening with batch-level diversity, while an adaptive gate excludes unreliable samples from the gradient. At the prediction level, an online logit adjustment corrects the residual class-distribution skew. CDIM outperforms the compared CLIP-based online TTA baselines on ImageNet-C, CIFAR10-C, and CIFAR100-C, and remains competitive in continual and mixed-domain TTA. Extensive analyses and ablation studies verify the contribution of each of its components. 

## Method and code map

| Paper | Code (`classification/methods/ours.py`) |
|---|---|
| Eq. (1)-(2), DINO-space text prototypes and DINO logits | `dino_logits` |
| Eq. (3), logit ensemble | `OURS.forward_and_adapt` |
| Eq. (4)-(5), adaptive confidence gate | `confidence_gate` |
| Eq. (6), GT-IM objective | `OURS.forward_and_adapt` |
| Eq. (8)-(9), online logit adjustment | `OnlineLogitAdjustment` |

CLIP and the frozen DINOv2 are wrapped in `models/multi_model.py`. Only the affine parameters of the normalization layers of CLIP (image and text encoders) are updated.

## Prerequisites
To use the repository, we provide a conda environment.
```bash
conda update conda
conda env create -f environment.yml
conda activate CDIM 
```
Pretrained weights are downloaded automatically: OpenAI CLIP through [OpenCLIP](https://github.com/mlfoundations/open_clip) and DINOv2 (`facebook/dinov2-base`) through the Hugging Face Hub. All experiments in the paper were run on a single NVIDIA V100 GPU.

## Usage

$\texttt{CDIM}$ is heavily built upon [test-time-adaptation](https://github.com/mariodoebler/test-time-adaptation) and [BATCLIP](https://github.com/sarthaxxxxx/BATCLIP).
<details open>
<summary>Features</summary>

- **Datasets**
  - `cifar10_c` [CIFAR10-C](https://zenodo.org/record/2535967#.ZBiI7NDMKUk)
  - `cifar100_c` [CIFAR100-C](https://zenodo.org/record/3555552#.ZBiJA9DMKUk)
  - `imagenet_c` [ImageNet-C](https://zenodo.org/record/2235448#.Yj2RO_co_mF)
  - After download the datasets, you need to set dataset root in `conf.py`: **_C.DATA_DIR** 

- **Models**
  - It is also possible to use the models provided by [OpenCLIP](https://github.com/mlfoundations/open_clip/tree/main).
  
- **Settings**
  - `reset_each_shift` Reset the model state after the adaptation to a domain. We follow this setting.

</details>

### Get Started
Once you’ve obtained any missing datasets, update the root data directory in `conf.py` by setting `_C.DATA_DIR = "./data"`. If your individual dataset folders use names other than those defined in the complete_data_dir_path mapping (also in `conf.py`), simply edit that dictionary to match your directory names.

Expected layout under `DATA_DIR`:
```
data/
├── CIFAR-10-C/      # <corruption>.npy, labels.npy (downloaded automatically if missing)
├── CIFAR-100-C/     # <corruption>.npy, labels.npy (downloaded automatically if missing)
└── ImageNet-C/      # <corruption>/<severity>/<class folder>/*.JPEG
```

### Run Experiments
CDIM uses `multi_test_time.py` (CLIP + DINOv2) with the `ours_multi.yaml` configs.
```bash
cd classification
python multi_test_time.py --cfg cfgs/imagenet_c/ours_multi.yaml SETTING reset_each_shift
```
or 
```bash
GPU=0 sh test.sh   # CIFAR10-C, CIFAR100-C, ImageNet-C in sequence
```

Optimizer and batch size:

| Benchmark | Optimizer | LR | Batch size |
|---|---|---|---|
| CIFAR10-C | AdamW | 1e-3 | 200 |
| CIFAR100-C | Adam | 5e-4 | 200 |
| ImageNet-C | AdamW | 5e-4 | 64 |


### Baselines
Single-backbone baselines (TENT, EATA, SAR, CoTTA, TPT, VTE, BATCLIP, and others) are run with `test_time.py` and the configs in `cfgs/`:
```bash
python test_time.py --cfg cfgs/cifar10_c/tent.yaml
python test_time.py --cfg cfgs/cifar10_c/batclip.yaml
```

Logs are written to `output/` and per-domain error rates to `output_log/`.

## Results

Online TTA accuracy (%) with CLIP ViT-B/16 at severity 5, mean over 15 corruptions (paper, Table 1):

| Method | ImageNet-C | CIFAR10-C | CIFAR100-C |
|---|---|---|---|
| Zero-shot CLIP | 24.5 | 61.2 | 35.8 |
| TENT | 25.2 | 61.9 | 37.0 |
| BATCLIP | 30.1 | 73.8 | 42.2 |
| SubTTA | 32.1 | 76.3 | 44.5 |
| CDIM (ours) | 36.9 | 79.8 | 48.2 |


## Citation 

```bibtex
@inproceedings{kim2026cdim,
  title={Bridging CLIP with DINO: Cross-Modal Information Maximization for Online Test-Time Adaptation},
  author={Kim, Taehoon and Hwang, Wonjun and Cho, Hyunsouk},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```

## Acknowledgements
This codebase builds on [test-time-adaptation](https://github.com/mariodoebler/test-time-adaptation), [BATCLIP](https://github.com/sarthaxxxxx/BATCLIP), [TENT](https://github.com/DequanWang/tent), [RobustBench](https://github.com/RobustBench/robustbench), [OpenCLIP](https://github.com/mlfoundations/open_clip) and [DINOv2](https://github.com/facebookresearch/dinov2).

## License
Released under the MIT License (see `LICENSE`). Portions derive from the repositories above, which are also MIT-licensed.
