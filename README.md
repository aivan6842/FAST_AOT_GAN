# MD-AOT-GAN · Efficient Image Inpainting

**Compressing a generative model to restore missing regions in 512 × 512 images with less compute and memory.**

This research project explores image restoration and object removal on resource-constrained devices. It distills an AOT-GAN teacher into a smaller student, then evaluates quantization against image quality, CPU latency and memory use.

[Read the distillation paper](https://github.com/user-attachments/files/26766440/Image.Inpainting.using.Small.Conditional.Generative.Models.pdf) · [Read the quantization paper](https://github.com/user-attachments/files/26766458/Towards_Open_Source_Image_Inpainting_On_Compute_and_Memory_Constrained_Devices.pdf) · [Results](#results-efficiency-and-image-quality) · [Run the project](#run-the-project)

| Smaller model | Faster CPU inference | Lower CPU memory |
| :--- | :--- | :--- |
| **47% fewer parameters** | **47% lower latency** | **55% less memory** |
| 15.2M → 8.1M with distillation | 11.476 s → 6.075 s with fused QAT | 3.10 → 1.39 GB with fused QAT |

Parameter counts: [Paper 1, Table 1](https://github.com/user-attachments/files/26766440/Image.Inpainting.using.Small.Conditional.Generative.Models.pdf). CPU measurements: [Paper 2, Table 2](https://github.com/user-attachments/files/26766458/Towards_Open_Source_Image_Inpainting_On_Compute_and_Memory_Constrained_Devices.pdf). These gains describe different variants: fused QAT is fastest; unfused QAT preserves image quality better.

## What was built

- **Model compression:** reduced the generator from eight AOT blocks to four using multilayer knowledge distillation and a frozen, pretrained encoder and decoder.
- **Training objectives:** matched intermediate teacher features and added a reconstruction objective focused on missing pixels.
- **Quantization experiments:** compared post-training quantization, quantization-aware training (QAT), and fused QAT using PyTorch FX and Brevitas.
- **Evaluation:** measured L1 error, PSNR, SSIM and FID across six mask sizes, alongside CPU profiling and visual comparisons.

**Stack:** Python · PyTorch · TorchVision · Brevitas · OpenCV · TensorBoard

## How it works

![Teacher and student architecture with multilayer feature distillation](images/AOT-GAN.png)

*Architecture from Paper 1, Figure 1. Each student block learns the representation produced by two teacher blocks.*

The model takes an RGB image and a binary mask (`1` marks pixels to replace). It predicts missing content, then combines that prediction with the original unmasked pixels:

$$
I_{\mathrm{out}} = (1-m)\odot I + m\odot G(I_{\mathrm{masked}},m)
$$

The papers define the additional training objectives as:

$$
\mathcal{L}_{\mathrm{MLKD}} = \operatorname{MSE}\!\left(
\operatorname{concat}[y_2,y_4,y_6,y_8],
\operatorname{concat}[\hat y_1,\hat y_2,\hat y_3,\hat y_4]\right)
$$

$$
\mathcal{L}_{\mathrm{FRL}}=\lVert I\odot m-\hat I\odot m\rVert_1
$$

$$
\mathcal{L}=\mathcal{L}_{\mathrm{AOT\text{-}GAN}}+
10^{-4}\mathcal{L}_{\mathrm{MLKD}}+0.2\mathcal{L}_{\mathrm{FRL}}
$$

Here, $y_i$ and $\hat y_i$ are teacher and student features. The base objective combines reconstruction, style, perceptual and adversarial losses. **Implementation detail:** the papers define focused reconstruction with L1; the checked-in `train.py` uses MSE for that term.

## Results: efficiency and image quality

The papers evaluate natural scenes from **Places2**, using a 40,000-image subset, a 5,000-image test set, 512 × 512 resolution and free-form masks covering 1–60% of the image.

![CPU inference latency and memory comparison across all five models](images/results/efficiency.svg)

*Redrawn from Paper 2, Table 2. Measurements use one core of an AMD EPYC 7453 server CPU; they are not mobile-device benchmarks. Memory is the reported total CPU memory, not checkpoint size.*

| Model | CPU latency ↓ | CPU memory ↓ |
| :--- | ---: | ---: |
| AOT-GAN baseline | 11.476 s | 3.10 GB |
| MD-AOT-GAN | 6.980 s | 1.75 GB |
| Post-training quantization (DPTQ) | 7.053 s | 1.96 GB |
| Quantization-aware training (QAT) | 7.029 s | 1.96 GB |
| Fused QAT | **6.075 s** | **1.39 GB** |

**Distillation alone cuts latency by 39%.** Fused QAT cuts it further, but introduces more visible reconstruction errors.

![PSNR and FID versus masked image area for baseline, distilled and quantized models](images/results/quality.svg)

*Redrawn from Paper 2, Table 1. Higher PSNR and lower FID are better. Larger missing regions make the quality gap more apparent.*

For a representative **20–30% mask**, the same table reports:

| Model | L1 ↓ | PSNR (dB) ↑ | SSIM ↑ | FID ↓ |
| :--- | ---: | ---: | ---: | ---: |
| AOT-GAN baseline | 0.017108 | 27.833 | 0.887708 | 4.410 |
| MD-AOT-GAN | 0.018502 | 27.245 | 0.880256 | 4.947 |
| DPTQ | 0.068310 | 16.765 | 0.821074 | 73.167 |
| QAT | 0.020252 | 26.760 | 0.873649 | 5.639 |
| Fused QAT | 0.030132 | 24.217 | 0.839936 | 18.018 |

**Takeaway:** QAT offers the strongest image quality among the quantized variants. Its PSNR and SSIM remain within 5% of baseline across all six mask ranges, but FID deteriorates more substantially at larger masks. The work demonstrates an efficiency–quality tradeoff; the second paper identifies remaining quality gaps before production deployment.

## Visual results from the paper

![Four scenes compared across masked input, baseline, distilled model, DPTQ, QAT and fused QAT](images/results/quantization-examples.png)

*Reproduced from [Paper 2, Figure 2, p. 8](https://github.com/user-attachments/files/26766458/Towards_Open_Source_Image_Inpainting_On_Compute_and_Memory_Constrained_Devices.pdf). Left to right: input, baseline AOT-GAN, MD-AOT-GAN, DPTQ, QAT, fused QAT. DPTQ leaves visible patches; QAT more closely matches the unquantized models.*

## Run the project

These are research scripts with configuration inside the Python files. **Update the paths before running:** several scripts contain original workstation and cluster paths. Training defaults to CUDA; `test.py` defaults to CPU. Dependency versions are not pinned, so an exact environment reproduction is not provided.

### 1. Clone and install

```bash
git clone --recurse-submodules https://github.com/aivan6842/FAST_AOT_GAN.git
cd FAST_AOT_GAN
# If already cloned:
git submodule update --init --recursive

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision numpy pillow opencv-python tqdm attrdict tensorboard
# For quantization experiments:
python -m pip install brevitas
```

Use a PyTorch/TorchVision pair compatible with your CUDA installation for training. `attrdict` is a legacy dependency and may require an older Python environment. Evaluation also needs the dependencies imported by `AOT_GAN/src/metric/metric.py`; consult the initialized submodule's setup instructions.

### 2. Prepare images, masks and weights

Download the Places2 pretrained generator using the [AOT-GAN project instructions](https://github.com/researchmm/AOT-GAN-for-Inpainting), and place it at the teacher path below. Training data and the teacher checkpoint are not bundled.

```text
data/
├── x-medium/
│   ├── train/                 # RGB training images
│   └── test/                  # RGB test images
└── masks/                    # Grayscale masks: white = replace
AOT_GAN/experiments/places2/
└── G0000000.pt               # Pretrained eight-block teacher
```

Use matching 512 × 512 images and masks for inference. Training applies its own image and mask transforms.

### 3. Train the distilled model

In `train.py`, set `train_data_path`, `test_data_path` and `teacher_model_path`. Adjust the final `train(...)` call to change epochs or loss weights. The checked-in run uses **50 epochs**, **batch size 16**, **AdamW**, and a **1e-4 learning rate** for both networks.

```bash
python train.py
tensorboard --logdir runs
```

Checkpoints are written to `models/`; losses are logged to `runs/`. The final student checkpoint is `models/student_generator_up_to_60_percent_mask_final.pt`.

### 4. Restore an image

Configure `test.py` before executing it:

| Setting | What to set |
| :--- | :--- |
| `half_size_args.block_num` | `4` for the distilled student; `8` for the teacher (the current default) |
| `student_final_model` | Path to the corresponding floating-point checkpoint |
| `image_paths`, `masks` | Lists of input images and matching masks |
| Final `postprocess(...).save(...)` | A local output filename; create its parent directory first |

The explicit image/mask lists and final save call control this script; changing `test_data_path` or `save_dir` alone is insufficient.

```bash
mkdir -p outputs
python test.py
```

### 5. Evaluate generated images

```bash
python eval.py \
  --real_dir data/x-medium/test \
  --fake_dir outputs \
  --metric mae psnr ssim fid
```

`eval.py` currently pairs sorted `*.jpg` ground truths with sorted `*_quant.png` predictions. Name predictions accordingly or edit the glob patterns, and ensure equal counts with matching sort order. The floating-point example script does not automatically produce that naming convention.

### 6. Explore quantization and profiling

| Entry point | Purpose |
| :--- | :--- |
| `quantization/brevitas_quant/brevitas_qat.py` | Fine-tune a Brevitas quantized student |
| `quantization/fx_graph_quant/fx_graph_quant_ptq.py` | Calibrate and convert with FX post-training quantization |
| `quantization/fx_graph_quant/fx_graph_quant_qat.py` | Train and convert an FX QAT model |
| `inference_latency.py` | Warm up and profile CPU inference time and memory |
| `main_models/` | Included Brevitas (`brev_qat.pt`) and FX (`fx__qat.pth`) checkpoints |

Update checkpoint, dataset, device and output paths throughout each script. Quantized checkpoints need their matching model construction and quantization configuration. Some experimental scripts include `pdb.set_trace()` breakpoints; remove these for unattended runs.

From the repository root, after configuring paths:

```bash
PYTHONPATH=.:quantization python quantization/brevitas_quant/brevitas_qat.py
python -m quantization.fx_graph_quant.fx_graph_quant_ptq
python -m quantization.fx_graph_quant.fx_graph_quant_qat
python inference_latency.py
```

## Papers and attribution

1. [**Image Inpainting using Small Conditional Generative Models**](https://github.com/user-attachments/files/26766440/Image.Inpainting.using.Small.Conditional.Generative.Models.pdf) — Alexei Ivanov and Mohammad Abdul Basit. Architecture, training, parameter counts and baseline comparisons. The paper also covers transformer models maintained in a [separate repository](https://github.com/abdulbasit312/transformer_inpaint).
2. [**Towards Open-Source Image Inpainting On Compute and Memory Constrained Devices**](https://github.com/user-attachments/files/26766458/Towards_Open_Source_Image_Inpainting_On_Compute_and_Memory_Constrained_Devices.pdf) — Alexei Ivanov. Quantization study, CPU benchmarks and qualitative results.

The `AOT_GAN` submodule derives from [Zeng et al.'s AOT-GAN implementation](https://github.com/researchmm/AOT-GAN-for-Inpainting), with modifications for intermediate feature outputs and quantization. This repository contains the distillation training, quantization experiments and evaluation scripts built around that backbone.

Chart data are transcribed from Paper 2, Tables 1–2. Regenerate the README charts with `python3 images/results/generate_charts.py` (standard library only).
