import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os
import pandas as pd
import matplotlib.pyplot as plt

def multi_model_predict_with_viz(img_path):
    MODEL_DIR = "models"
    CLASSES = ['Healthy', 'Rust', 'Spot']
    # Color mapping for the chart
    COLOR_MAP = {'Healthy': 'green', 'Rust': 'red', 'Spot': 'orange'}
    results = []

    # 1. Image Preprocessing
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    # 2. Collect Predictions
    for model_file in sorted(os.listdir(MODEL_DIR)):
        if model_file.endswith('.keras'): # Only load the new format
            model_path = os.path.join(MODEL_DIR, model_file)
            try:
                model = tf.keras.models.load_model(model_path)
                preds = model.predict(img_array, verbose=0)
                idx = np.argmax(preds)
                conf = np.max(preds) * 100
                
                results.append({
                    "Model": model_file.replace('_modified.keras', ''),
                    "Prediction": CLASSES[idx],
                    "Confidence": conf
                })
            except Exception as e:
                continue

    df = pd.DataFrame(results)

    # 3. Create the Visualization
    plt.figure(figsize=(12, 6))
    bars = plt.bar(df['Model'], df['Confidence'], 
                   color=[COLOR_MAP[p] for p in df['Prediction']])
    
    plt.title(f"Model Comparison: {os.path.basename(img_path)}", fontsize=15)
    plt.ylabel("Confidence (%)", fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 110) # Give room for labels

    # Add text labels on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f'{yval:.1f}%', ha='center', va='bottom')

    # Add a legend manually
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], color='green', lw=4, label='Healthy'),
                       Line2D([0], [0], color='red', lw=4, label='Rust'),
                       Line2D([0], [0], color='orange', lw=4, label='Spot')]
    plt.legend(handles=legend_elements, loc='upper left')

    plt.tight_layout()
    plt.savefig('comparison_chart.png') # Saves to your project folder
    print("\nChart saved as 'comparison_chart.png'")
    plt.show()

if __name__ == "__main__":
    TEST_IMAGE = "test_image.jpg"
    if os.path.exists(TEST_IMAGE):
        multi_model_predict_with_viz(TEST_IMAGE)
    else:
        print("Error: test_image.jpg not found.")