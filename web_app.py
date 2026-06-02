from flask import Flask, render_template, Response
from flask import send_from_directory
import cv2
import os
import main_landmark

app = Flask(__name__)

# ---------------- HOME PAGE ----------------
@app.route('/')
def home():
    return render_template('welcome.html')


# ---------------- CALCULATOR PAGE ----------------
@app.route('/calculator')
def calculator():
    return render_template('index.html')


# ---------------- GESTURE DESCRIPTION PAGE ----------------
@app.route('/description')
def description():
    gesture_folder = os.path.join("static", "gestures")

    gestures = []

    if os.path.exists(gesture_folder):
        for file in os.listdir(gesture_folder):
            if file.endswith(".jpg") or file.endswith(".png"):
                gesture_name = file.split(".")[0]
                gestures.append(gesture_name)

    gestures.sort()

    return render_template("description.html", gestures=gestures)


# ---------------- GUIDE PAGE ----------------
@app.route("/guide")
def guide():
    return render_template("guide.html")
@app.route('/download_guide')
def download_guide():
    return send_from_directory(
        directory=os.path.join(app.root_path, 'static'),
        path='AI_Gesture_Calculator_Guide.pdf',
        as_attachment=True
    )

# ---------------- VIDEO STREAM ----------------
def generate_frames():
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        # Process frame using your AI model
        frame = main_landmark.process_frame(frame)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True)
