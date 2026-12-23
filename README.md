![Pneumonia Detection](docs/banner.svg)

# Pneumonia Detection Using DenseNet121

**[Try the live demo](https://palantiharika.github.io/ai/demos/xray.html)** · [Portfolio](https://palantiharika.github.io/ai/)

[Open Classification report on GitHub Pages](https://palantiharika.github.io/Pneumonia-Detection-Using-DenseNet121/)

Inspect an evaluation.json file from the DenseNet121 project or enter a confusion matrix. This educational calculator accepts counts only. It does not diagnose patients.

A deep learning model that looks at a chest X-ray and predicts **pneumonia** or **normal**. This was a four-person college team project at Vasireddy Venkatadri Institute of Technology.

> This is a student project for learning. It is not a medical tool and must not be used for diagnosis.

## My part: data preprocessing

A model learns better from clean, consistent images. I prepared the X-rays before training:

| Step | What it does |
|---|---|
| Resize | Makes every image 224 x 224 pixels, the size DenseNet121 expects |
| Rescale | Changes pixel values from 0-255 to 0-1 |
| Augment | Rotates up to 20 degrees, zooms up to 20% and flips the training images, so the model sees more variety |

Only the training images are augmented. The validation and test images are just resized and rescaled, so the test stays fair.

## How the model works

1. **DenseNet121**, already trained on ImageNet, finds patterns in the X-ray. Its layers are frozen.
2. A pooling layer, a 256-unit dense layer and 50% dropout are added on top.
3. A sigmoid output gives a probability. Above 0.5 means pneumonia.

## Data and result

| | Images |
|---|---|
| Training | 5,216 |
| Validation | 16 |
| Test | 624 |

**Test accuracy: 88.8%** on 624 images, from the first 20-epoch run in the notebook.

## What we would improve

- Use a bigger validation set, because 16 images are too few to tune with
- Balance the two classes
- Add Grad-CAM heatmaps to show which part of the X-ray led to the prediction

## Files

- `app.py`: upload an X-ray and see the prediction (`streamlit run app.py`)
- `evaluate.py`: checks the saved model on the test images
- `pneumonia_detection (1).ipynb`: preprocessing, training and testing
- `Pneumonia_Detection_Research_Paper (2).pdf`: our paper
- `Pneumonia_Detection.pdf`: project document

**Built with:** Python, TensorFlow, Keras, NumPy, Scikit-learn, Matplotlib

**Team:** Jampala Manasa, Kanugula Venkata Dyuthisri, Koya Amrutha and Palanti Harika, guided by Nagababu Pachhala

## Exporting test results

Use Python 3.10+ with TensorFlow and scikit-learn. Supply your own trained single-output model and held-out test directory containing NORMAL and PNEUMONIA subfolders.

```sh
python evaluate.py --model pneumonia_model.h5 --test-dir chest_xray/test --output evaluation.json
```

Rows are true labels and columns are predictions, in NORMAL then PNEUMONIA order. Scores above 0.5 count as positive. The JSON includes class metrics, sensitivity and specificity. The notebook result above is historical. Run `python -m pytest test_evaluate.py` with pytest installed to check the arithmetic using synthetic examples without TensorFlow.
