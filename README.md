# Autocolorization-of-B-W-Images
Built a machine learning model in Python that automatically colorizes grayscale images using deep learning techniques.

**Goal:** Prove you understand Deep Learning (CNNs, Autoencoders, Color Spaces).

**Step 1:** Create a new GitHub repository named `deep-learning-image-colorization`.
**Step 2:** Create a file named `README.md`.
**Step 3:** Paste this content.

```markdown
# 🎨 Auto-Colorization of B&W Images

**Status:** Completed Project (Archived)
**Tech Stack:** Python, PyTorch/TensorFlow, NumPy, Lab Color Space

## 📖 Project Overview
Built a Deep Learning model capable of hallucinating plausible colors for grayscale images. The model treats image colorization as a regression problem, predicting the `a` and `b` (color) channels of the Lab color space given the `L` (grayscale) channel as input.

## 🏗️ Model Architecture (Autoencoder)
The model utilizes a Convolutional Neural Network (CNN) in an Encoder-Decoder configuration (similar to U-Net).

```mermaid
graph LR
    Input[Input: Grayscale L-Channel] --> Encoder
    
    subgraph EncoderBlock [Encoder Downsampling]
    Encoder --> C1[Conv2D + ReLU]
    C1 --> C2[Strided Conv / MaxPool]
    C2 --> C3[Feature Extraction bottleneck]
    end
    
    C3 --> Decoder
    
    subgraph DecoderBlock [Decoder Upsampling]
    Decoder --> U1[UpSampling]
    U1 --> U2[Conv2D + Tanh Activation]
    end
    
    U2 --> Output[Output: ab-Channels]
    Input --> Merge((Merge))
    Output --> Merge
    Merge --> Final[Result: Final RGB Image]

```
## 🧠 Technical Approach

### 1. The Lab Color Space Strategy
Instead of predicting RGB values directly (which is unstable because color is mixed across 3 channels), I operated in the **CIE Lab** color space.
* **Input:** The **L-channel** (Lightness/Black & White).
* **Prediction:** The network predicts only the **a-channel** (Green-Red) and **b-channel** (Blue-Yellow).
* This reduced the dimensionality of the problem by 33%.

### 2. Training Pipeline
* **Dataset:** Used a subset of the ImageNet dataset / COCO dataset.
* **Preprocessing:** Converted RGB training images to Lab. Separated L from ab.
* **Loss Function:** Mean Squared Error (MSE) was used to minimize the difference between predicted `ab` values and ground truth `ab` values.

### 3. Challenges & Solutions
* **Desaturated Outputs:** Early models produced sepia-tone images. I solved this by experimenting with **Class Rebalancing**, giving higher weights to rare colors (like bright reds/blues) in the loss function so the model wouldn't default to "safe" gray/brown averages.
