import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report

model = load_model("tomato.h5")

val_dir = "D:\\Do_an_tot_nghiep\\val"
img_size = 128
batch_size = 32

val_datagen = ImageDataGenerator(rescale=1./255)

val_data = val_datagen.flow_from_directory(
    val_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=False
)

y_pred_probs = model.predict(val_data)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = val_data.classes

cm = confusion_matrix(y_true, y_pred)

class_names = list(val_data.class_indices.keys())
class_names = [name.replace("Tomato___", "") for name in class_names]

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names)
plt.title("Confusion Matrix tren tap validation", fontsize=16)
plt.xlabel("NHAN DU DOAN", fontsize=14, labelpad=5, weight="bold")
plt.ylabel("NHAN THUC TE", fontsize=14, labelpad=5, weight="bold")
plt.xticks(rotation=45, ha="right", fontsize=12)
plt.yticks(rotation=0, fontsize=12)
plt.tight_layout()
plt.show()

print("\nBao cao phan loai:")
print(classification_report(y_true, y_pred, target_names=class_names))
