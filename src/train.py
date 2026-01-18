import os
import matplotlib.pyplot as plt
import pandas as pd
from data_loader import get_data_generators
from model_factory import build_model

def train_multiple_models():
    DATA_PATH = "data"
    # The paper compares 8; added more popular architectures
    MODELS_TO_TRAIN = [
        "MobileNetV3Small", "MobileNetV2", "ResNet50", 
        "InceptionV3", "VGG16", "DenseNet121", 
        "Xception", "EfficientNetB0"
    ]
    results = []

    train_gen, val_gen = get_data_generators(DATA_PATH)

    for name in MODELS_TO_TRAIN:
        print(f"\n{'='*20}\nTRAINING MODEL: {name}\n{'='*20}")
        
        model = build_model(name)
        
        # Increased epochs to 10 for better convergence
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=10, 
            verbose=1
        )

        # Save model and results
        if not os.path.exists('models'): os.makedirs('models')
        model.save(f'models/{name}_modified.keras')
        
        final_acc = history.history['val_accuracy'][-1]
        results.append({"Model": name, "Val_Accuracy": final_acc})

    # Save a comparison CSV
    df = pd.DataFrame(results)
    df.to_csv("model_comparison_results.csv", index=False)
    print("\nComparison table saved to model_comparison_results.csv")

if __name__ == "__main__":
    train_multiple_models()