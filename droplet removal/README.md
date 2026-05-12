# WeatherDiffusion RainDrop-Only

This project is a simplified **RainDrop-only** version of WeatherDiffusion for image restoration using patch-based denoising diffusion models.

The original multi-weather setup has been reduced to focus only on the **raindrop removal** task. The project keeps only the RainDrop dataset loader and the core diffusion/restoration model files.

## Project Structure

```text
.
├── configs/
│   └── raindrop.yml
├── datasets/
│   ├── __init__.py
│   └── raindrop.py
├── models/
│   ├── __init__.py
│   ├── ddm.py
│   ├── restoration.py
│   └── unet.py
├── utils/
│   ├── __init__.py
│   ├── logging.py
│   ├── metrics.py
│   ├── optimize.py
│   └── sampling.py
├── calculate_psnr_ssim.py
├── eval_diffusion.py
├── train_diffusion.py
├── LICENSE
└── .gitignore
```

## Main Features

- RainDrop-only image restoration pipeline
- Patch-based denoising diffusion model
- Training support through `train_diffusion.py`
- Evaluation/restoration support through `eval_diffusion.py`
- PSNR and SSIM evaluation script
- Simplified dataset registration with only `RainDrop`

## Supported Task

This version only supports:

```text
Raindrop Removal
```

The supported dataset class is:

```python
RainDrop
```


## Dataset Structure

The RainDrop dataset should be placed under the data directory defined in `configs/raindrop.yml`.

Expected structure:

```text
data/
└── raindrop/
    ├── train/
    │   ├── input/
    │   └── gt/
    └── test/
        ├── input/
        ├── gt/
        └── raindroptesta.txt
```

### Training Data

For training, the loader expects:

```text
data/raindrop/train/input/
data/raindrop/train/gt/
```

The original RainDrop training split contains 861 input images. If the number of training images is different, check `datasets/raindrop.py` because the loader may include an assertion for the expected dataset size.

### Test Data

For evaluation, the loader expects:

```text
data/raindrop/test/raindroptesta.txt
```

The file list should contain paths to the input images. Ground-truth paths are inferred by replacing `input` with `gt`.

## Installation

Create a Python environment and install the required dependencies.

```bash
pip install torch torchvision
pip install opencv-python pillow numpy pyyaml tqdm
```

A CUDA-enabled GPU is recommended for training and evaluation.

## Configuration

The main configuration file is:

```text
configs/raindrop.yml
```

This file should define settings such as:

- dataset name
- data directory
- image size
- batch size
- number of training epochs
- optimizer settings
- diffusion steps
- model architecture parameters

Make sure the dataset name is set to:

```yaml
data:
  dataset: RainDrop
```

## Training

To train the RainDrop restoration model:

```bash
python train_diffusion.py --config raindrop.yml
```

To resume from a checkpoint:

```bash
python train_diffusion.py --config raindrop.yml --resume path/to/checkpoint.pth.tar
```

Checkpoints are saved under the checkpoint directory configured in the training code and configuration file.

## Evaluation / Restoration

To restore RainDrop test images using a trained checkpoint:

```bash
python eval_diffusion.py --config raindrop.yml --resume path/to/checkpoint.pth.tar
```

Optional arguments:

```bash
python eval_diffusion.py \
  --config raindrop.yml \
  --resume path/to/checkpoint.pth.tar \
  --grid_r 16 \
  --sampling_timesteps 25 \
  --image_folder results/images/
```

### Important Arguments

| Argument | Description |
|---|---|
| `--config` | Name of the config file inside the `configs/` folder |
| `--resume` | Path to the trained checkpoint |
| `--grid_r` | Overlap/grid step used during patch-based restoration |
| `--sampling_timesteps` | Number of DDIM sampling steps |
| `--image_folder` | Directory where restored images are saved |

## Output

Restored images are saved under:

```text
results/images/
```

The exact output subdirectory depends on the dataset name and evaluation settings.

## PSNR / SSIM Evaluation

After generating restored images, update the paths in:

```text
calculate_psnr_ssim.py
```

Set:

```python
gt_path = '/PATH/TO/GROUND_TRUTH/'
results_path = '/PATH/TO/MODEL_OUTPUTS/'
```

Then run:

```bash
python calculate_psnr_ssim.py
```

The script calculates average PSNR and SSIM between the restored outputs and ground-truth images.

## Notes

- This repository is simplified for RainDrop restoration only.
- `datasets/__init__.py` only exports `RainDrop`.
- `train_diffusion.py` is used for model training.
- `eval_diffusion.py` is used for image restoration/evaluation.
- `models/ddm.py` contains the denoising diffusion training logic.
- `models/restoration.py` contains the restoration pipeline.
- `models/unet.py` defines the diffusion U-Net model.
- `utils/` contains helper functions for logging, optimization, sampling, and metrics.

## Troubleshooting

### `ModuleNotFoundError`

Make sure you run commands from the project root directory:

```bash
python train_diffusion.py --config raindrop.yml
```

The project root should contain `configs/`, `datasets/`, `models/`, and `utils/`.

### Dataset path error

Check the `data_dir` value in `configs/raindrop.yml`. The RainDrop data should exist under:

```text
<data_dir>/data/raindrop/
```

### Missing checkpoint during evaluation

`eval_diffusion.py` requires a trained checkpoint. If the checkpoint path is missing or incorrect, restoration will not run correctly.

### CUDA out of memory

Try reducing:

- batch size
- image size
- number of patches
- manual batching size inside the sampling code

## License

See the `LICENSE` file for license information.
