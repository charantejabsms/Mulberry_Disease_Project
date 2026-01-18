# 🍃 Mulberry Disease Detection Project

This project uses Deep Learning to identify diseases in Mulberry leaves. It compares 8 different CNN architectures (MobileNet, ResNet, Inception, etc.) to find the most accurate model for plant pathology.

**Developed by:** Charan Teja B S  
**Champion Model:** DenseNet121 (91.7% Accuracy)

---

## 💻 System Requirements

- **Python:** Version 3.10 or higher
- **OS:** Windows 10/11, macOS (Intel/Apple Silicon), or Linux
- **Disk Space:** ~1.5 GB (mostly for the pre-trained models)

---

## 🚀 Setup Instructions

### 1. Clone the Repository

Open your terminal or command prompt and run:

```bash
git clone https://github.com/charantejabsms/Mulberry_Disease_Project.git
cd Mulberry_Disease_Project
```

### 2. Create a Virtual Environment

This prevents library conflicts with your system's Python.

**On macOS/Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

**On Windows:**

```bash
python -m venv venv
.\venv\Scripts\activate
```

### 3. Install Dependencies

Ensure your virtual environment is active (you should see `(venv)` in the terminal) and run:

```bash
pip install -r requirements.txt
```

---

## 🔍 How to Run Predictions

You do **not** need to train the models. The 8 trained models are already included in the `/models` directory.

### Step 1: Prepare your Image

- Find a picture of a Mulberry leaf (Healthy, Rust, or Spot).
- Place it in the main `Mulberry_Disease_Project` folder.
- Rename the file to `test_image.jpg`.

### Step 2: Run the Multi-Model Comparison

Execute the comparison script:

```bash
python3 src/multi_predict.py
```

> **Note:** On Windows, use `python` instead of `python3` if needed.

### Step 3: View Results

- **Terminal:** A table will appear showing the diagnosis and confidence percentage for all 8 models.
- **Visual:** A bar chart will pop up color-coded by disease type (Green: Healthy, Red: Rust, Orange: Spot).
- **Saved File:** A file named `comparison_chart.png` will be generated in your folder.

---

## 📊 Model Comparison Leaderboard

| Model Architecture | Val Accuracy | Performance Note                       |
| ------------------ | ------------ | -------------------------------------- |
| DenseNet121        | 91.71%       | Highest precision for complex spots    |
| MobileNetV2        | 89.86%       | Optimized for mobile/low-power         |
| InceptionV3        | 88.94%       | Excellent feature extraction           |
| VGG16              | 85.25%       | Reliable but heavy architecture        |
| ResNet50           | 64.51%       | Needs more epochs for full convergence |

---

## 🛠 Project Structure

- `src/`: Contains Python scripts for training (`train.py`), model logic (`model_factory.py`), and multi-prediction (`multi_predict.py`).
- `models/`: Contains the saved `.keras` files for all 8 architectures.
- `data/`: (Ignored by Git) Folder where raw leaf images are stored during training.
- `requirements.txt`: List of all Python libraries needed.

---
