import numpy as np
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

img_path = "D:\\Do_an_tot_nghiep\\val\\Tomato___Target_Spot\\0a458dfc-b513-44f2-a3ce-dab4c3adb939___Com.G_TgS_FL 8166.JPG"

img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

pred_probs = model.predict(img_array)[0]
predicted_class = np.argmax(pred_probs)

pred_probs_percent = pred_probs * 100

print("== Mang xac suat du doan (phan tram) ==")
print(", ".join([f"{p:.5f}%" for p in pred_probs_percent]))

plt.imshow(img)
plt.axis('off')
plt.title(f"Du doan: {class_names[predicted_class]} ({pred_probs_percent[predicted_class]:.5f}%)")
plt.show()
