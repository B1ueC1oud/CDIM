<div align="center">

## $\texttt{Bridging CLIP with DINO}$: Cross-Modal Information Maximization <br> for Online Test-Time Adaptation


[Taehoon Kim<sup>1</sup>](https://github.com/B1ueC1oud), [Wonjun Hwang<sup>1</sup>](https://scholar.google.com/citations?user=-I8AfBAAAAAJ&hl=ko), [Hyunsouk Cho<sup>2</sup>]()
<br>
<sup>1</sup> Korea University <sup>2</sup> Ajou University
<br>
NeurIPS 2026 

✍🏻 [Paper]() 🔗 [Project]()
</div>

</div>


## Abstract 
Vision-language models such as CLIP enable zero-shot classification from arbitrary class names, but under test-time corruptions, their visual encoder projects distorted features onto incorrect textual anchors with high confidence—a phenomenon we term \emph{modality bias}. Standard entropy minimization reinforces these overconfident errors, triggering a destructive confirmation-bias loop that collapses the predicted label distribution. We propose \textsc{CDIM} (Cross-Modal Information Maximization), an online test-time adaptation method that breaks this loop at three levels. At the \emph{representation level}, a frozen self-supervised DINO backbone is combined with CLIP via a cross-covariance logit ensemble; by projecting text prototypes into DINO's geometric space—rather than the reverse—the classifier operates free of text bias. At the \emph{optimization level}, a gated information-maximization objective (GT-IM) pairs per-sample sharpening with batch-level diversity, while an adaptive gate excludes unreliable samples from the gradient. At the \emph{prediction level}, an online logit adjustment corrects the residual class-distribution skew. Ultimately, \textsc{CDIM} validates its broad effectiveness by delivering robust, competitive performance across demanding setups, including continual TTA, mixed-domain shifts, and diverse domain generalization benchmarks

## Prerequisites
To use the repository, we provide a conda environment.
```bash
conda update conda
conda env create -f environment.yml
conda activate CDIM 
```

## Usage

$\texttt{CDIM}$ is heavily built upon [TENT](https://github.com/mariodoebler/test-time-adaptation) and [BATCLIP](https://github.com/sarthaxxxxx/BATCLIP).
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


### Run Experiments
Example run, 
```bash
python test_time.py --cfg cfgs/imagenet_c/ours.yaml MODEL.ARCH VIT-B-16 MODEL.WEIGHTS openai MODEL.USE_CLIP True SETTING reset_each_shift
```
or 
```bash
sh test.sh #first you need to set test.sh
```

You can head over to the config files to change the parameters.







