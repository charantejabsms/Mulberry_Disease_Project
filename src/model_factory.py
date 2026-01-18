import tensorflow as tf
from tensorflow.keras import layers, models

def build_model(model_name, num_classes=3):
    input_shape = (224, 224, 3)
    
    # 1. Select the Base Backbone
    if model_name == "MobileNetV3Small":
        base_model = tf.keras.applications.MobileNetV3Small(input_shape=input_shape, include_top=False, weights='imagenet')
    elif model_name == "MobileNetV2":
        base_model = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    elif model_name == "ResNet50":
        base_model = tf.keras.applications.ResNet50(input_shape=input_shape, include_top=False, weights='imagenet')
    elif model_name == "InceptionV3":
        base_model = tf.keras.applications.InceptionV3(input_shape=input_shape, include_top=False, weights='imagenet')
    elif model_name == "VGG16":
        base_model = tf.keras.applications.VGG16(input_shape=input_shape, include_top=False, weights='imagenet')
    elif model_name == "DenseNet121":
        base_model = tf.keras.applications.DenseNet121(input_shape=input_shape, include_top=False, weights='imagenet')
    elif model_name == "Xception":
        base_model = tf.keras.applications.Xception(input_shape=input_shape, include_top=False, weights='imagenet')
    elif model_name == "EfficientNetB0":
        base_model = tf.keras.applications.EfficientNetB0(input_shape=input_shape, include_top=False, weights='imagenet')
    else:
        raise ValueError(f"Model {model_name} not implemented yet.")

    base_model.trainable = False # Transfer Learning: Freeze base layers

    # 2. Add the Paper's Modification Layers
    x = base_model.output
    x = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    
    # 3. Final Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs=base_model.input, outputs=outputs)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model