# Animal Image Classifier (MobileNetV2 Transfer Learning)

An image-classification project built in Google Colab. It uses transfer learning with **MobileNetV2** (pretrained on ImageNet) to classify animal images (e.g. Deer, Dog, Hen, Rabbit, Sheep).

## DEMO FILE

https://drive.google.com/file/d/1p5wS89CfW-7usoZ45LCd-L3KKbfSEL6j/view?usp=sharing

## What the notebook does

1. Loads and unzips the animal image dataset (from Google Drive in Colab)
2. Preprocesses images: resize to 100×100, normalize, and augment (rotation, zoom, horizontal flip)
3. Builds a model: frozen MobileNetV2 base + global average pooling + Dense(128) + softmax head
4. Trains and evaluates the model
5. Runs predictions on a separate set of test images
6. Compares optimizers (Adam, SGD, RMSprop), learning rates, and batch sizes
7. Reports the best vs. worst configuration with a classification report and confusion matrix

## Run it

**In Colab (easiest):** open `Project_Assignment.ipynb` in Colab via
`https://colab.research.google.com/github/frslkmn/animal_images_classifier/blob/main/Project_Assignment.ipynb`

The notebook expects this layout in your Google Drive:

```
My Drive/Assignment 3/
├── Dataset_Of_animal_Images.zip
└── test_images/
```

**Locally:**

```bash
pip install -r requirements.txt
jupyter notebook Project_Assignment.ipynb
```

You will need to remove the `google.colab` drive-mount cell and change the dataset paths to point to your local copy.

## Dataset

The dataset is not included in this repository. Place your own copy at the paths used in the notebook (or update them).

## Tech stack

Python, TensorFlow/Keras, scikit-learn, Matplotlib, Seaborn, NumPy
