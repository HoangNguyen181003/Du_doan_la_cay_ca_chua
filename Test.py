import numpy as np
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

model = load_model('tomato.h5')

class_names = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites_Two_spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]

folder_path = "D:\\Tomato___Late_blight"

true_label = "Tomato___Late_blight"
true_label_index = class_names.index(true_label)

total = 0
correct = 0
wrong_files = []

for filename in os.listdir(folder_path):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        total += 1
        img_path = os.path.join(folder_path, filename)
        img = image.load_img(img_path, target_size=(128, 128))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        pred = model.predict(img_array, verbose=0)
        predicted_class = np.argmax(pred, axis=1)[0]
        if predicted_class == true_label_index:
            correct += 1
        else:
            wrong_files.append((filename, class_names[predicted_class]))

accuracy = correct / total * 100
print(f"\nAccuracy tren tap '{true_label}': {accuracy:.2f}% ({correct}/{total})")

if wrong_files:
    print("\nCac anh du doan sai:")
    for fname, wrong_class in wrong_files:
        print(f"{fname}: Du doan -> {wrong_class}")
else:
    print("\nKhong co anh nao du doan sai!")
