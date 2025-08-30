from tensorflow.keras.preprocessing.image import ImageDataGenerator

val_dir = "D:\\Do_an_tot_nghiep\\val"

val_datagen = ImageDataGenerator(rescale=1./255)

val_data = val_datagen.flow_from_directory(
    val_dir,
    target_size=(128, 128),
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

print("Mapping class name -> label index:")
for class_name, label in val_data.class_indices.items():
    print(f"{class_name}: {label}")
