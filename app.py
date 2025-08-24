from flask import Flask, render_template, Response
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

app = Flask(__name__)   # ✅ FIXED

# Load model
model = load_model(r'mobilenetv2_lab_instruments.h5')
class_names = ['petri_dish', 'microscope_slide', 'Test tube']
IMG_SIZE = 224

# Start webcam
camera = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            # Preprocess frame for prediction
            img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            img = img.astype("float32") / 255.0
            img = img_to_array(img)
            img = np.expand_dims(img, axis=0)

            # Predict
            preds = model.predict(img)
            class_index = np.argmax(preds)
            confidence = np.max(preds)
            label = f"{class_names[class_index]} ({confidence * 100:.2f}%)"

            # Display label on frame
            cv2.putText(frame, label, (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)

            # Convert frame to JPEG for streaming
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':   # ✅ FIXED
    app.run(debug=True)
