import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import gradio as gr

# Load mô hình
model = load_model('tomato.h5')

# Danh sách lớp bệnh
class_names = [
    "Tomato___Bacterial_spot (Bệnh đốm vi khuẩn)",
    "Tomato___Early_blight (Bệnh đốm nâu)",
    "Tomato___Late_blight (Bệnh mốc sương)",
    "Tomato___Leaf_Mold (Bệnh mốc đốm lá dưới)",
    "Tomato___Septoria_leaf_spot (Bệnh đốm xám)",
    "Tomato___Spider_mites_Two_spotted_spider_mite (Bệnh do nhện đỏ cắn)",
    "Tomato___Target_Spot (Bệnh đốm vòng)",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus (Bệnh xoăn lá)",
    "Tomato___Tomato_mosaic_virus (Bệnh khảm trên cây cà chua)",
    "Tomato___healthy (Các lá cà chua khỏe mạnh)"
]


def predict(pil_img):
    pil_img.save("temp.jpg")  
    img = image.load_img("temp.jpg", target_size=(128, 128))  
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)
    predicted_class = np.argmax(pred, axis=1)[0]
    return f"Dự đoán: {class_names[predicted_class]}"

# Giao diện Gradio
interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Tải ảnh lá cà chua"),
    outputs=gr.Textbox(label="Kết quả dự đoán"),
    title="Nhận diện bệnh lá cà chua bằng CNN",
    description="Chọn một ảnh lá cà chua để hệ thống dự đoán loại bệnh.",
    allow_flagging="never",
    submit_btn="Gửi",
    clear_btn="Xóa"
)

# Chạy ứng dụng
interface.launch()
