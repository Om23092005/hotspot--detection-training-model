# Hotspot and Panel Detection (TensorFlow/Keras + OpenCV)

End-to-end solution to detect and count hotspots in thermal solar panel
images, plus map hotspots to panel indices, using your Roboflow YOLO
export dataset in `archive/ImageSet`.

## Project structure

- `config.py` – paths, hyperparameters, class definitions.
- `dataset.py` – loads images and YOLO labels, creates segmentation masks.
- `unet_model.py` – U-Net architecture in TensorFlow/Keras.
- `train.py` – training script (train/val, callbacks, model saving).
- `infer.py` – single-image inference, counting, hotspot-to-panel mapping,
  and OpenCV visualization.

## Setup

```bash
pip install -r requirements.txt
```

Make sure the dataset from Roboflow is present under:

- `archive/ImageSet/train/images` and `train/labels`
- `archive/ImageSet/valid/images` and `valid/labels`
- `archive/ImageSet/test/images` and `test/labels`

## Training

```bash
python train.py
```

This will train the U-Net segmentation model using YOLO annotations
converted to masks and save the best checkpoint to:

- `models/unet_hotspot_panel.h5`

## Inference

```bash
python infer.py --image archive/ImageSet/test/images/your_image.jpg \
                --output output.png \
                --show 1
```

The script will print:

- total number of panels in the image (count of anomaly/panel regions),
- total number of hotspots (MultiHotSpot + SingleHotSpot regions),
- mapping of hotspots to panel indices (e.g., panel 3, panel 7).

It will also generate an overlay image with:

- green boxes and `P{index}` labels for panels,
- red boxes and labels (class + panel index) for hotspots.

You can adjust hyperparameters and thresholds in `config.py` if needed.
