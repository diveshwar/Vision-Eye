from flask import Flask, render_template, request, redirect, url_for
import os
import cv2
import numpy as np
from werkzeug.utils import secure_filename

import urllib.request

# ✅ Auto-download Haar Cascade if not already present
cascade_url = "https://github.com/opencv/opencv/raw/master/data/haarcascades/haarcascade_frontalface_default.xml"
cascade_path = "haarcascade_frontalface_default.xml"

try:
    urllib.request.urlretrieve(cascade_url, cascade_path)
    print("✅ Haar Cascade file downloaded successfully!")
except Exception as e:
    print("⚠️ Could not download Haar Cascade:", e)

app = Flask(__name__)

# Folder setup
UPLOAD_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'static/outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return 'No file uploaded', 400
    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)

    # Process the uploaded image
    processed_files = process_image(file_path, filename)

    return render_template('index.html',
                           filename=filename,
                           processed_files=processed_files)


def process_image(filepath, filename):
    """Apply image processing techniques to uploaded image."""
    img = cv2.imread(filepath)

    if img is None:
        return {}

    # 1️⃣ Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2️⃣ Apply Gaussian Blur
    blurred = cv2.GaussianBlur(img, (7, 7), 0)

    # 3️⃣ Thresholding (binary)
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    # 4️⃣ Edge Detection (Canny)
    edges = cv2.Canny(gray, 100, 200)

    # Save processed images
    results = {
        "original": filepath,
        "blurred": os.path.join(OUTPUT_FOLDER, f"blurred_{filename}"),
        "thresholded": os.path.join(OUTPUT_FOLDER, f"thresholded_{filename}"),
        "edges": os.path.join(OUTPUT_FOLDER, f"edges_{filename}")
    }

    cv2.imwrite(results["blurred"], blurred)
    cv2.imwrite(results["thresholded"], thresh)
    cv2.imwrite(results["edges"], edges)

    return results


@app.route('/display/<path:filename>')
def display_image(filename):
    return redirect(url_for('static', filename=filename), code=301)

@app.route('/shape-detect', methods=['GET', 'POST'])
def shape_detect():
    if request.method == 'GET':
        return render_template('shape.html')

    if 'file' not in request.files:
        return 'No file uploaded', 400
    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)

    # Process the image for shape detection
    processed_shape_file = detect_shapes(file_path, filename)

    return render_template('shape.html', filename=filename, processed_shape_file=processed_shape_file)


def detect_shapes(filepath, filename):
    """Detect and label geometric shapes using contour detection."""
    img = cv2.imread(filepath)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1)
    edges = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 500:  # ignore small noise
            approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
            x, y, w, h = cv2.boundingRect(approx)

            # Identify shape based on number of sides
            sides = len(approx)
            if sides == 3:
                shape_name = "Triangle"
            elif sides == 4:
                aspect_ratio = float(w) / h
                if 0.95 < aspect_ratio < 1.05:
                    shape_name = "Square"
                else:
                    shape_name = "Rectangle"
            elif sides > 4:
                shape_name = "Circle"
            else:
                shape_name = "Polygon"

            cv2.drawContours(img, [approx], -1, (0, 255, 255), 2)
            cv2.putText(img, shape_name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)

    output_file = os.path.join(OUTPUT_FOLDER, f"shapes_{filename}")
    cv2.imwrite(output_file, img)
    return output_file

@app.route("/hough", methods=["GET", "POST"])
def hough_transform():
    if request.method == "POST":
        file = request.files["file"]
        filename = file.filename
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        # Read image
        img = cv2.imread(filepath)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)

        # Detect lines using Hough Transform
        lines = cv2.HoughLines(edges, 1, np.pi / 180, 120)
        line_img = img.copy()
        if lines is not None:
            for line in lines:
                rho, theta = line[0]
                a = np.cos(theta)
                b = np.sin(theta)
                x0 = a * rho
                y0 = b * rho
                x1 = int(x0 + 1000 * (-b))
                y1 = int(y0 + 1000 * (a))
                x2 = int(x0 - 1000 * (-b))
                y2 = int(y0 - 1000 * (a))
                cv2.line(line_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Detect circles using Hough Circle Transform
        circle_img = img.copy()
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=50,
            param1=100,
            param2=30,
            minRadius=10,
            maxRadius=100
        )

        if circles is not None:
            circles = np.uint16(np.around(circles))
            for i in circles[0, :]:
                cv2.circle(circle_img, (i[0], i[1]), i[2], (255, 0, 255), 3)
                cv2.circle(circle_img, (i[0], i[1]), 2, (0, 255, 0), 3)

        # Save processed outputs
        line_filename = f"hough_lines_{filename}"
        circle_filename = f"hough_circles_{filename}"
        cv2.imwrite(os.path.join(app.config["OUTPUT_FOLDER"], line_filename), line_img)
        cv2.imwrite(os.path.join(app.config["OUTPUT_FOLDER"], circle_filename), circle_img)

        return render_template(
            "hough.html",
            filename=filename,
            line_file=line_filename,
            circle_file=circle_filename
        )

    return render_template("hough.html")

@app.route("/motion", methods=["GET", "POST"])
def motion_detection():
    if request.method == "POST":
        file = request.files["file"]
        filename = file.filename
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        cap = cv2.VideoCapture(filepath)
        if not cap.isOpened():
            print("⚠️ Error: Could not open video file.")
            return render_template("motion.html", error="Invalid video file.")

        # ✅ Get metadata safely
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 1 or fps > 100:
            fps = 20.0  # Fallback FPS for compatibility

        # ✅ FIX: Prevent double extension
        base_name = os.path.splitext(filename)[0]
        motion_filename = f"motion_{base_name}.mp4"
        out_path = os.path.join(app.config["OUTPUT_FOLDER"], motion_filename)

        # ✅ Write in browser-safe format (MP4)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

        ret, frame1 = cap.read()
        ret2, frame2 = cap.read()

        while ret and ret2:
            diff = cv2.absdiff(frame1, frame2)
            gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
            dilated = cv2.dilate(thresh, None, iterations=3)
            contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                if cv2.contourArea(contour) < 500:
                    continue
                (x, y, w, h) = cv2.boundingRect(contour)
                cv2.rectangle(frame1, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame1, "Motion Detected", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            out.write(frame1)
            frame1 = frame2
            ret2, frame2 = cap.read()

        cap.release()
        out.release()
        cv2.destroyAllWindows()

        print(f"✅ Motion video saved at: {out_path}")
        return render_template("motion.html", video_file=motion_filename)

    return render_template("motion.html")

@app.route("/face-detect", methods=["GET", "POST"])
def face_detect():
    if request.method == "POST":
        file = request.files["file"]
        filename = file.filename
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        # Load the image
        img = cv2.imread(filepath)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Load Haar Cascade
        cascade_path = "haarcascade_frontalface_default.xml"
        face_cascade = cv2.CascadeClassifier(cascade_path)

        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        for (x, y, w, h) in faces:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

        output_path = os.path.join(app.config["OUTPUT_FOLDER"], f"face_{filename}")
        cv2.imwrite(output_path, img)

        print(f"✅ Face detection completed: {len(faces)} faces found")
        return render_template("face.html", image_file=f"outputs/face_{filename}", face_count=len(faces))

    return render_template("face.html")


if __name__ == '__main__':
    app.run(debug=True)
