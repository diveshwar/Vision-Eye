# 🧠 VisionEye – Intelligent Computer Vision Dashboard

**VisionEye** is an interactive web-based **Computer Vision Dashboard** built using **Flask** and **OpenCV**.  
It allows users to upload images and videos, perform visual analysis, and apply computer vision algorithms such as image processing, shape and region detection, motion tracking, and face recognition — all within an intuitive dark-mode dashboard.

---

## 🚀 Features

- 🎨 **Image Processing** – Blurring, Thresholding, Noise addition, Denoising, and Edge Detection.  
- 🧩 **Shape & Region Detection** – Detect geometric shapes and extract contours from images.  
- 📏 **Hough Transform** – Line and circle detection using Hough Transform algorithms.  
- 🚗 **Vision & Motion Tracking** – Detect moving objects in video feeds through frame differencing.  
- 🧬 **Face Recognition** – Real-time face detection using Haar Cascade Classifiers.  
- 🌓 **Modern Dark UI Dashboard** – Built with HTML5, CSS3, and Flask templates.

---

## 🖥️ Tech Stack

| Category | Technologies |
|-----------|---------------|
| **Frontend** | HTML5, CSS3, Jinja2 Templates |
| **Backend** | Flask (Python) |
| **Computer Vision** | OpenCV, NumPy, TensorFlow |
| **Visualization** | Matplotlib |
| **Environment** | VS Code / Google Colab |
| **Version Control** | Git + GitHub |

---

## 📂 Project Structure
VisionEye/
│
├── app.py # Main Flask application
├── templates/ # HTML templates for each feature
│ ├── base.html
│ ├── index.html
│ ├── motion.html
│ ├── shape.html
│ └── face.html
│
├── static/ # CSS, JS, and output files
│ ├── styles/
│ └── outputs/
│
├── haarcascade_frontalface_default.xml # Model for face detection
├── requirements.txt # (Optional) Python dependencies
└── README.md # Project documentation


---

## ⚙️ Installation and Setup

### 1️⃣ Clone the repository
```bash
git clone https://github.com/your-username/VisionEye.git
cd VisionEye

2️⃣ Create a virtual environment
python -m venv venv

3️⃣ Activate the virtual environment

On Windows:

venv\Scripts\activate


On Mac/Linux:

source venv/bin/activate

4️⃣ Install dependencies
pip install flask opencv-python numpy tensorflow matplotlib

5️⃣ Run the Flask app
python app.py


Then open your browser and visit 👉 http://127.0.0.1:5000
