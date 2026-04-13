# 🌿 Smart Plant Health Detection System

> **Hackathon-ready** | **Farmer-friendly** | **Mobile-deployable**

An AI-powered plant disease detection system that helps farmers identify diseases
from leaf photographs using Deep Learning (CNN & MobileNetV2).

---

## 🎯 What It Does

Upload a leaf photo → Get instant disease detection → Follow treatment recommendations

| Input | Output |
|-------|--------|
| 📷 Leaf image (JPG/PNG) | 🌱 Plant name |
| | 🦠 Disease name |
| | 📊 Confidence % |
| | 📋 Disease description |
| | 💊 Treatment steps |

---

## 🏗️ Project Structure

```
plant_health_detection/
│
├── dataset/                    ← Place PlantVillage dataset here
│   ├── Tomato_Early_Blight/
│   ├── Tomato_Late_Blight/
│   ├── Potato_Late_Blight/
│   ├── Corn_Common_Rust/
│   └── ...
│
├── models/                     ← Auto-created after training
│   ├── plant_disease_model.h5  ← Trained CNN model
│   ├── mobilenet_model.h5      ← MobileNetV2 model
│   ├── plant_disease_model.tflite ← Mobile model
│   ├── class_indices.json      ← Class label mapping
│   └── training_history.png    ← Accuracy/loss graph
│
├── src/
│   ├── data_preprocessing.py   ← Step 1: Dataset loading & augmentation
│   ├── model_cnn.py            ← Steps 2+3: CNN architecture & training
│   ├── model_mobilenet.py      ← Step 9: MobileNetV2 transfer learning
│   ├── predictor.py            ← Step 5: Prediction engine
│   ├── disease_info.py         ← Step 6: Disease info dictionary
│   ├── tflite_converter.py     ← Step 8: TFLite conversion
│   └── utils.py                ← Plotting, TTS, helpers
│
├── app.py                      ← Step 7: Streamlit Web UI
├── train.py                    ← Training entry point
├── predict_cli.py              ← CLI prediction tool
├── colab_notebook.ipynb        ← Google Colab all-in-one
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset

Download the [PlantVillage dataset from Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)
and place it in the `dataset/` folder:

```
dataset/
├── Tomato_Early_Blight/
│   ├── image_001.jpg
│   ├── image_002.jpg
│   └── ...
├── Tomato_Late_Blight/
├── Potato_Late_Blight/
└── ...
```

### 3. Train the Model

```bash
# Train custom CNN (10 epochs, default)
python train.py

# Train with MobileNetV2 (better accuracy)
python train.py --mobilenet

# Custom settings
python train.py --epochs 20 --batch-size 16

# Train + convert to TFLite in one step
python train.py --convert-tflite

# Validate without training (dry run)
python train.py --dry-run
```

### 4. Launch the Web UI

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

### 5. CLI Prediction (Optional)

```bash
# Basic prediction
python predict_cli.py --image path/to/leaf.jpg

# Marathi output
python predict_cli.py --image leaf.jpg --lang mr

# With voice output
python predict_cli.py --image leaf.jpg --voice

# Show top-5 predictions
python predict_cli.py --image leaf.jpg --top-k 5

# Use MobileNetV2 model
python predict_cli.py --image leaf.jpg --model models/mobilenet_model.h5

# Use TFLite model
python predict_cli.py --image leaf.jpg --tflite
```

---

## 🧠 Model Architecture

### Custom CNN
```
Input (128×128×3)
    │
    ├─ Conv2D(32, 3×3, ReLU) → BatchNorm → MaxPool(2×2)
    ├─ Conv2D(64, 3×3, ReLU) → BatchNorm → MaxPool(2×2)
    ├─ Conv2D(128, 3×3, ReLU) → BatchNorm → MaxPool(2×2)
    │
    ├─ Flatten
    ├─ Dense(128, ReLU) → Dropout(0.5)
    └─ Dense(num_classes, Softmax)
```

### MobileNetV2 (Transfer Learning)
```
Input (128×128×3)
    │
    ├─ MobileNetV2 (pretrained, ImageNet) — frozen
    ├─ GlobalAveragePooling2D
    ├─ Dense(256, ReLU) → Dropout(0.3)
    ├─ Dense(128, ReLU) → Dropout(0.3)
    └─ Dense(num_classes, Softmax)
    
Phase 2: Fine-tune layers 100+ with LR=1e-5
```

---

## 🦠 Supported Disease Classes (15)

| Plant | Disease | Severity |
|-------|---------|----------|
| Tomato | Early Blight | Moderate |
| Tomato | Late Blight | Severe |
| Tomato | Leaf Mold | Moderate |
| Tomato | Septoria Leaf Spot | Moderate |
| Tomato | Healthy | ✅ None |
| Potato | Early Blight | Moderate |
| Potato | Late Blight | Severe |
| Potato | Healthy | ✅ None |
| Corn | Common Rust | Moderate |
| Corn | Gray Leaf Spot | Moderate |
| Corn | Healthy | ✅ None |
| Pepper | Bacterial Spot | Moderate |
| Pepper | Healthy | ✅ None |
| Apple | Black Rot | Severe |
| Apple | Scab | Moderate |

---

## 📱 Mobile Deployment (TFLite)

```bash
# Convert trained model to TFLite
python train.py --convert-tflite

# Or manually
python -c "from src.tflite_converter import convert_to_tflite; convert_to_tflite()"
```

Copy `models/plant_disease_model.tflite` to your Android app:
```
app/src/main/assets/plant_disease_model.tflite
```

---

## 🌐 Google Colab

Open `colab_notebook.ipynb` to run the entire pipeline in Google Colab:
- No local GPU required
- Dataset download included
- All 10 steps in sequential cells

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🧠 Custom CNN | 3-block convolutional network |
| 🚀 MobileNetV2 | Transfer learning, higher accuracy |
| 📱 TFLite | Android deployment, offline inference |
| 🌐 Multilingual | English + Marathi support |
| 🔊 Voice Output | Text-to-Speech via pyttsx3 |
| 📊 Severity Levels | None / Moderate / Severe |
| 💊 Treatments | Detailed 5-step treatment guides |
| 📥 Report Download | Exportable health reports |
| 🎨 Dark UI | Premium Streamlit interface |

---

## 🛠️ Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| Image Size | 128×128 | Input image dimensions |
| Batch Size | 32 | Images per training batch |
| Epochs | 10 | Training iterations |
| Train Split | 80% | Training data proportion |
| Val Split | 20% | Validation data proportion |
| Optimizer | Adam | Learning rate: 0.001 |
| Loss | categorical_crossentropy | Multi-class classification |
| Augmentation | rotation±20°, zoom 20%, flip | Prevents overfitting |

---

## 📋 Requirements

```
tensorflow >= 2.10.0
keras
opencv-python
numpy
matplotlib
streamlit >= 1.28.0
Pillow
pyttsx3
scikit-learn
tqdm
```

---

## 🏆 Hackathon Tips

1. **Quick Demo**: Use `--dry-run` to validate setup without training
2. **Fast Training**: Use `--epochs 5` for a quick demo model
3. **Best Results**: Use `--mobilenet` for highest accuracy
4. **Mobile Ready**: Always run `--convert-tflite` before the demo
5. **Marathi Demo**: Toggle language in the sidebar for judges

---

*Built with ❤️ for farmers. Powered by AI.*
