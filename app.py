import base64, io, cv2, numpy as np
import mediapipe as mp
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ── MediaPipe Pose (loaded once at startup) ──
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
pose_detector = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

@app.route("/")
def option():
    return render_template("option.html")

@app.route("/therapist_login")
def therapist_login():
    return render_template("login.html")

@app.route("/patient_login")
def patient_login():
    return render_template("patient_login.html")

@app.route("/exercise")
def exercise():
    return render_template("exercise.html")

@app.route("/signup")
def signup():
    return render_template("signup.html")

@app.route("/patient_register")
def patient_register():
    return render_template("patientregister.html")

@app.route("/patient_dashboard")
def patient_dashboard():
    return render_template("patientdashboard.html")

@app.route("/patientChat")
def patientChat():
    return render_template("patientChat.html")

@app.route("/therapistDashboard")
def therapistDashboard():
    return render_template("therapistDashboard.html")

@app.route("/therapistChat")
@app.route("/therapistChat/<patient_name>")
def therapistChat(patient_name="Sarah Jenkins"):
    return render_template("therapistChat.html", patient_name=patient_name)

# ── MediaPipe Pose Analysis Endpoint ──
@app.route("/analyse_frame", methods=["POST"])
def analyse_frame():
    """
    Accepts JSON: { "frame": "<base64-jpeg>" }
    Returns JSON: { "frame": "<base64-jpeg-with-skeleton>" }
    """
    try:
        data = request.get_json(force=True)
        b64 = data.get("frame", "")
        # Strip data URL prefix if present
        if "," in b64:
            b64 = b64.split(",", 1)[1]

        img_bytes = base64.b64decode(b64)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "bad frame"}), 400

        # Flip horizontally to match the mirrored video
        frame = cv2.flip(frame, 1)

        # Run MediaPipe Pose
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose_detector.process(rgb)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
            )

        # Encode back to JPEG
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        out_b64 = base64.b64encode(buf).decode("utf-8")
        return jsonify({"frame": "data:image/jpeg;base64," + out_b64})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)