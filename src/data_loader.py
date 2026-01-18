import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def get_data_generators(data_dir):
    """
    Creates augmented data streams for training and validation.
    Target size 224x224 is the standard for MobileNetV3 and ResNet.
    """
    datagen = ImageDataGenerator(
        rescale=1./255,            # Pixel normalization [0,1]
        rotation_range=30,         # As per reference paper
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2       # 20% for testing during training
    )

    train_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        subset='training'
    )

    val_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        subset='validation'
    )

    return train_gen, val_gen

if __name__ == "__main__":
    # Test if the script can see your 'data' folder
    train, val = get_data_generators('data')
    print("Success: Data Loader is functional.")