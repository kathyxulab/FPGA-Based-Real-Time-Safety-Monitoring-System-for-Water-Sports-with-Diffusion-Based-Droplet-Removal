# FPGA-Based Real-Time Safety Monitoring System for Water Sports with Diffusion-Based Droplet Removal

This repository contains two computer vision modules for water-related scene analysis:

1. **Droplet Removal**  
   A RainDrop-only WeatherDiffusion module for removing raindrops from images.

2. **Swimming Detection**  
   A YOLOv8-based detection module for identifying water sport / water safety states.

The two modules can be used independently, or combined into a preprocessing-and-detection pipeline:

```text
Input Image / Video Frame
        ↓
Droplet Removal
        ↓
Swimming Detection
        ↓
Detected State: drowning / swimming / person out of water
```

## Repository Structure

```text
.
├── droplet removal/
│   ├── configs/
│   ├── datasets/
│   ├── models/
│   ├── utils/
│   ├── calculate_psnr_ssim.py
│   ├── eval_diffusion.py
│   ├── train_diffusion.py
│   ├── README.md
│   ├── LICENSE
│   └── .gitignore
│
└── swimming detection/
    ├── templates/
    ├── best.pt
    ├── yolov8n.pt
    ├── camera_yolov8_flask.py
    ├── camera_yolov8.py
    ├── camera.py
    ├── README.md
    └── LICENSE
```

## Module 1: Droplet Removal

The `droplet removal` module is a simplified RainDrop-only version of WeatherDiffusion.

It focuses on image restoration under raindrop degradation. The purpose of this module is to remove raindrops from input images before they are used by the detection model.

### Main Files

| File / Folder | Description |
|---|---|
| `configs/` | Configuration files, including the RainDrop config |
| `datasets/` | RainDrop dataset loader |
| `models/` | Diffusion model, U-Net, and restoration logic |
| `utils/` | Sampling, optimization, logging, and metric utilities |
| `train_diffusion.py` | Training entry point |
| `eval_diffusion.py` | Evaluation / restoration entry point |
| `calculate_psnr_ssim.py` | PSNR and SSIM evaluation script |

### Expected Dataset Structure

The RainDrop dataset should follow this structure:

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

### Training

From inside the `droplet removal` directory:

```bash
python train_diffusion.py --config raindrop.yml
```

To resume training:

```bash
python train_diffusion.py --config raindrop.yml --resume path/to/checkpoint.pth.tar
```

### Evaluation / Restoration

```bash
python eval_diffusion.py --config raindrop.yml --resume path/to/checkpoint.pth.tar
```

Optional example:

```bash
python eval_diffusion.py \
  --config raindrop.yml \
  --resume path/to/checkpoint.pth.tar \
  --grid_r 16 \
  --sampling_timesteps 25 \
  --image_folder results/images/
```

### Output

Restored images are saved to the output directory defined by the evaluation script, usually under:

```text
results/images/
```

## Module 2: Swimming Detection

The `swimming detection` module uses YOLOv8 to detect water sport / water safety states from camera or video frames.

The supported classes are:

```text
drowning
swimming
person out of water
```

### Main Files

| File / Folder | Description |
|---|---|
| `best.pt` | Custom trained YOLOv8 model weights |
| `yolov8n.pt` | YOLOv8 nano base model weights |
| `camera_yolov8_flask.py` | Flask-based webcam detection app |
| `camera_yolov8.py` | YOLOv8 camera detection script |
| `camera.py` | Basic camera script |
| `templates/` | HTML templates for the Flask app |
| `README.md` | Module-level documentation |

### Detection Classes

| Class | Meaning |
|---|---|
| `drowning` | A person is detected as being in a possible drowning state |
| `swimming` | A person is detected as swimming normally |
| `person out of water` | A person is detected outside the water |

### Run Flask Detection App

From inside the `swimming detection` directory:

```bash
python camera_yolov8_flask.py
```

Then open the Flask web page in a browser. The video stream is usually available through the `/video_feed` route.

### Model Weights

The detection script loads:

```text
best.pt
```

Make sure `best.pt` is in the same directory as the detection script, or update the model path in the Python file.

## Combined Pipeline

The two modules can be combined for more robust detection in rainy or wet-camera scenarios.

### Recommended Workflow

```text
1. Capture image or video frame
2. Use droplet removal to restore the frame
3. Send the restored frame to YOLOv8 swimming detection
4. Display detection result and bounding boxes
```

### Example Concept

```python
# Pseudocode only

frame = capture_frame()

clean_frame = droplet_removal_model.restore(frame)

detections = yolo_model(clean_frame)

display(detections)
```

This can help when raindrops on the lens or camera cover reduce detection accuracy.

## Installation

It is recommended to create a separate Python environment.

```bash
python -m venv venv
```

Activate the environment.

On Windows:

```bash
venv\Scripts\activate
```

On macOS / Linux:

```bash
source venv/bin/activate
```

Install common dependencies:

```bash
pip install torch torchvision
pip install ultralytics flask opencv-python pillow numpy pyyaml tqdm
```

A CUDA-enabled GPU is strongly recommended for the diffusion-based droplet removal module.

## Suggested Development Order

1. Run the YOLOv8 swimming detection module first.
2. Confirm that `best.pt` loads correctly.
3. Run the Flask camera stream.
4. Prepare the RainDrop dataset.
5. Test droplet restoration using a trained checkpoint.
6. Combine restored frames with the YOLOv8 detector.

## Notes

- The `droplet removal` module requires a trained diffusion checkpoint for evaluation.
- The `swimming detection` module requires `best.pt` for custom class detection.
- The two modules are currently organized as separate folders.
- For real-time use, YOLOv8 detection is suitable for webcam streaming, while diffusion-based droplet removal may be computationally expensive.
- For a real-time system, consider using droplet removal as an offline preprocessing step or optimizing the restoration model.

## Troubleshooting

### `ModuleNotFoundError`

Run scripts from inside the correct module folder.

For droplet removal:

```bash
cd "droplet removal"
python train_diffusion.py --config raindrop.yml
```

For swimming detection:

```bash
cd "swimming detection"
python camera_yolov8_flask.py
```

### YOLO model not found

Check that `best.pt` exists in the `swimming detection` folder.

### Camera does not open

Check whether the webcam index is correct:

```python
cv2.VideoCapture(0)
```

If needed, try changing `0` to `1`.

### Missing RainDrop dataset

Check the dataset path in:

```text
droplet removal/configs/raindrop.yml
```

The expected dataset root should contain:

```text
data/raindrop/
```

### CUDA out of memory

For droplet removal, reduce:

- image size
- batch size
- patch number
- sampling batch size

For YOLOv8 detection, try a smaller model or lower camera resolution.

## Citation

If you use this project, the droplet removal module, the water sports safety monitoring pipeline, or any related implementation in your research, please cite the following paper:

```bibtex
@article{fan2026fpga,
  author={Fan, Xue and Xu, Katherine and Jiang, Wei and Zhang, Song and Bai, Yueyin},
  journal={IEEE Embedded Systems Letters}, 
  title={FPGA-Based Real-Time Safety Monitoring System for Water Sports with Diffusion-Based Droplet Removal}, 
  year={2026},
  volume={},
  number={},
  pages={1-1},
  keywords={Field programmable gate arrays;Central Processing Unit;Adders;Integrated circuits;Circuits;Application specific integrated circuits;Electronic circuits;Videos;Electronic mail;Video equipment;Real-time computing;safety monitoring system;FPGA-based acceleration;diffusion model;SW/HW co-design},
  doi={10.1109/LES.2026.3690742}
}
```

## License

Each module includes its own `LICENSE` file. Please check the license information inside each folder before redistribution or publication.

## Acknowledgements

This project combines:

- WeatherDiffusion-style image restoration for RainDrop removal
- YOLOv8-based object detection for water safety state recognition
