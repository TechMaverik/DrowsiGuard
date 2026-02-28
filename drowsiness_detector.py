import tkinter as tk
from tkinter import messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageTk
import time
import threading
import os

# ── Eye Aspect Ratio Calculation ──
def eye_aspect_ratio(eye_points):
    """
    Calculate Eye Aspect Ratio (EAR).
    EAR = (vertical distances) / (horizontal distance)
    When eye is open: EAR is high (~0.3)
    When eye is closed: EAR is low (~0.1)
    """
    # Vertical distances
    A = np.linalg.norm(eye_points[1] - eye_points[5])
    B = np.linalg.norm(eye_points[2] - eye_points[4])
    # Horizontal distance
    C = np.linalg.norm(eye_points[0] - eye_points[3])
    ear = (A + B) / (2.0 * C)
    return ear

# ── Constants ──
EAR_THRESHOLD = 0.25        # Below this = eye closed
CLOSED_FRAMES_LIMIT = 20    # Frames before alarm triggers (~2 seconds at 10fps)
YAWN_THRESHOLD = 0.6        # Mouth open ratio for yawn detection

class DrowsinessDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("DrowsiGuard - Driver Drowsiness Detection System")
        self.root.geometry("1050x720")
        self.root.configure(bg="#0d1117")
        self.root.resizable(True, True)

        # State variables
        self.cap = None
        self.running = False
        self.closed_counter = 0
        self.alarm_on = False
        self.total_blinks = 0
        self.total_yawns = 0
        self.eye_was_closed = False

        # Load face/eye detectors (Haar Cascades - built into OpenCV)
        cascade_path = cv2.data.haarcascades
        self.face_cascade = cv2.CascadeClassifier(cascade_path + "haarcascade_frontalface_default.xml")
        self.eye_cascade  = cv2.CascadeClassifier(cascade_path + "haarcascade_eye.xml")

        # Try to load facial landmark predictor (dlib) - optional
        self.dlib_available = False
        try:
            import dlib
            self.detector  = dlib.get_frontal_face_detector()
            predictor_path = "shape_predictor_68_face_landmarks.dat"
            if os.path.exists(predictor_path):
                self.predictor = dlib.shape_predictor(predictor_path)
                self.dlib_available = True
        except ImportError:
            pass

        self.build_ui()

    # ─────────────────────────────────────────
    def build_ui(self):
        # ── Title Bar ──
        title_frame = tk.Frame(self.root, bg="#161b22", pady=14)
        title_frame.pack(fill="x")

        tk.Label(
            title_frame,
            text="DrowsiGuard – Driver Drowsiness Detection",
            font=("Georgia", 20, "bold"),
            fg="#58a6ff", bg="#161b22",
        ).pack()
        tk.Label(
            title_frame,
            text="Real-time eye and yawn monitoring for road safety",
            font=("Georgia", 10, "italic"),
            fg="#8b949e", bg="#161b22",
        ).pack()

        # ── Control Bar ──
        ctrl = tk.Frame(self.root, bg="#0d1117", pady=10)
        ctrl.pack(fill="x", padx=20)

        btn_cfg = dict(font=("Consolas", 11, "bold"), relief="flat",
                       cursor="hand2", padx=16, pady=8, borderwidth=0)

        self.start_btn = tk.Button(ctrl, text="▶  Start Detection",
                                   bg="#238636", fg="white",
                                   command=self.start_detection, **btn_cfg)
        self.start_btn.pack(side="left", padx=(0, 10))

        self.stop_btn = tk.Button(ctrl, text="⏹  Stop Detection",
                                  bg="#da3633", fg="white",
                                  command=self.stop_detection,
                                  state="disabled", **btn_cfg)
        self.stop_btn.pack(side="left", padx=(0, 20))

        # Sensitivity selector
        tk.Label(ctrl, text="Sensitivity:", fg="#8b949e", bg="#0d1117",
                 font=("Consolas", 11)).pack(side="left", padx=(0, 6))
        self.sens_var = tk.StringVar(value="Medium")
        sens_menu = ttk.Combobox(ctrl, textvariable=self.sens_var,
                                 values=["Low", "Medium", "High"],
                                 state="readonly", width=10,
                                 font=("Consolas", 11))
        sens_menu.pack(side="left", padx=(0, 20))
        sens_menu.bind("<<ComboboxSelected>>", self.update_sensitivity)

        # Alert toggle
        self.alert_var = tk.BooleanVar(value=True)
        tk.Checkbutton(ctrl, text="Sound Alert", variable=self.alert_var,
                       bg="#0d1117", fg="#8b949e",
                       selectcolor="#0d1117",
                       font=("Consolas", 11),
                       activebackground="#0d1117").pack(side="left")

        # ── Main Area ──
        main_frame = tk.Frame(self.root, bg="#0d1117")
        main_frame.pack(fill="both", expand=True, padx=20, pady=10)

        # Camera Feed (left)
        cam_frame = tk.Frame(main_frame, bg="#161b22", bd=2, relief="flat")
        cam_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))
        tk.Label(cam_frame, text="CAMERA FEED", font=("Consolas", 10, "bold"),
                 fg="#8b949e", bg="#161b22").pack(pady=(8, 0))
        self.cam_label = tk.Label(cam_frame, bg="#161b22",
                                  text="Press  ▶ Start Detection  to begin",
                                  fg="#30363d", font=("Georgia", 13, "italic"))
        self.cam_label.pack(fill="both", expand=True, padx=8, pady=8)

        # Stats Panel (right)
        stats_frame = tk.Frame(main_frame, bg="#161b22", width=260)
        stats_frame.pack(side="left", fill="y")
        stats_frame.pack_propagate(False)

        tk.Label(stats_frame, text="DETECTION STATS",
                 font=("Consolas", 11, "bold"),
                 fg="#58a6ff", bg="#161b22").pack(pady=(14, 6), padx=16)

        # Status indicator
        self.status_canvas = tk.Canvas(stats_frame, width=220, height=60,
                                       bg="#161b22", highlightthickness=0)
        self.status_canvas.pack(pady=6)
        self.draw_status("IDLE", "#6e7681")

        # Stats boxes
        stats_data = [
            ("EAR Value",    "ear_lbl",    "—",     "#e3b341"),
            ("Eye Status",   "eye_lbl",    "—",     "#3fb950"),
            ("Closed Frames","closed_lbl", "0",     "#f85149"),
            ("Total Blinks", "blink_lbl",  "0",     "#79c0ff"),
            ("Total Yawns",  "yawn_lbl",   "0",     "#d2a8ff"),
        ]
        for title, attr, init, color in stats_data:
            box = tk.Frame(stats_frame, bg="#21262d", pady=10, padx=12)
            box.pack(fill="x", padx=16, pady=4)
            tk.Label(box, text=title, font=("Consolas", 9),
                     fg="#8b949e", bg="#21262d").pack(anchor="w")
            lbl = tk.Label(box, text=init, font=("Consolas", 14, "bold"),
                           fg=color, bg="#21262d")
            lbl.pack(anchor="w")
            setattr(self, attr, lbl)

        # Reset button
        tk.Button(stats_frame, text="↺  Reset Counters",
                  bg="#21262d", fg="#8b949e",
                  font=("Consolas", 10), relief="flat", cursor="hand2",
                  command=self.reset_stats).pack(pady=12, padx=16, fill="x")

        # ── Alert Banner ──
        self.alert_banner = tk.Label(
            self.root, text="",
            font=("Georgia", 14, "bold"),
            fg="white", bg="#0d1117", pady=4
        )
        self.alert_banner.pack(fill="x")

        # ── Status Bar ──
        self.status_var = tk.StringVar(value="Ready — Click Start Detection to begin monitoring")
        tk.Label(self.root, textvariable=self.status_var,
                 font=("Consolas", 10), fg="#6e7681",
                 bg="#010409", anchor="w", padx=12, pady=5
                 ).pack(fill="x", side="bottom")

    # ─────────────────────────────────────────
    def draw_status(self, text, color):
        self.status_canvas.delete("all")
        self.status_canvas.create_oval(10, 15, 40, 45, fill=color, outline="")
        self.status_canvas.create_text(55, 30, text=text,
                                       anchor="w", fill=color,
                                       font=("Consolas", 14, "bold"))

    def update_sensitivity(self, event=None):
        global EAR_THRESHOLD, CLOSED_FRAMES_LIMIT
        sens = self.sens_var.get()
        if sens == "Low":
            EAR_THRESHOLD = 0.20; CLOSED_FRAMES_LIMIT = 30
        elif sens == "Medium":
            EAR_THRESHOLD = 0.25; CLOSED_FRAMES_LIMIT = 20
        else:  # High
            EAR_THRESHOLD = 0.28; CLOSED_FRAMES_LIMIT = 12
        self.status_var.set(f"Sensitivity set to {sens} (EAR: {EAR_THRESHOLD}, Frames: {CLOSED_FRAMES_LIMIT})")

    def reset_stats(self):
        self.closed_counter = 0
        self.total_blinks   = 0
        self.total_yawns    = 0
        self.closed_lbl.config(text="0")
        self.blink_lbl.config(text="0")
        self.yawn_lbl.config(text="0")
        self.ear_lbl.config(text="—")
        self.eye_lbl.config(text="—")

    # ─────────────────────────────────────────
    def start_detection(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error",
                                 "Could not open webcam!\nMake sure a camera is connected.")
            return
        self.running = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.draw_status("MONITORING", "#3fb950")
        self.status_var.set("Monitoring started — Stay alert!")

        # Run in background thread so UI stays responsive
        t = threading.Thread(target=self.detection_loop, daemon=True)
        t.start()

    def stop_detection(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.cam_label.config(image="",
                              text="Press  ▶ Start Detection  to begin")
        self.draw_status("STOPPED", "#6e7681")
        self.alert_banner.config(text="", bg="#0d1117")
        self.status_var.set("Detection stopped.")

    # ─────────────────────────────────────────
    def detection_loop(self):
        """Main loop: capture frame → detect face & eyes → analyse → update UI"""
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)          # Mirror view
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            ear_value  = None
            eye_closed = False

            # ── FACE DETECTION ──
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
            )

            for (fx, fy, fw, fh) in faces:
                cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), (88, 166, 255), 2)

                face_roi_gray  = gray[fy:fy+fh, fx:fx+fw]
                face_roi_color = frame[fy:fy+fh, fx:fx+fw]

                # ── EYE DETECTION inside face region ──
                eyes = self.eye_cascade.detectMultiScale(
                    face_roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(20, 20)
                )

                eye_count = 0
                for (ex, ey, ew, eh) in eyes[:2]:  # max 2 eyes
                    eye_count += 1
                    cv2.rectangle(face_roi_color,
                                  (ex, ey), (ex+ew, ey+eh), (63, 185, 80), 2)

                # Simple EAR approximation using eye count and detection confidence
                # Full EAR needs dlib landmarks; here we use a simulated value
                if len(faces) > 0:
                    if eye_count == 0:
                        ear_value  = 0.10   # both eyes closed
                        eye_closed = True
                    elif eye_count == 1:
                        ear_value  = 0.20   # one eye closed / partial
                        eye_closed = True
                    else:
                        ear_value  = 0.32   # both eyes open
                        eye_closed = False

                # Label on frame
                ear_text = f"EAR: {ear_value:.2f}" if ear_value else "EAR: --"
                cv2.putText(frame, ear_text,
                            (fx, fy - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (88, 166, 255), 2)

            # ── DROWSINESS LOGIC ──
            if len(faces) > 0 and ear_value is not None:
                if ear_value < EAR_THRESHOLD:
                    self.closed_counter += 1
                    # Blink detection: just closed this frame
                    if not self.eye_was_closed:
                        self.eye_was_closed = True
                else:
                    if self.eye_was_closed:   # eye just opened again
                        self.total_blinks += 1
                    self.eye_was_closed = False
                    self.closed_counter = max(0, self.closed_counter - 1)

                # Alarm trigger
                if self.closed_counter >= CLOSED_FRAMES_LIMIT:
                    self.alarm_on = True
                    cv2.putText(frame, "DROWSINESS ALERT!",
                                (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                                1.2, (0, 0, 255), 3)
                    cv2.rectangle(frame, (0, 0),
                                  (frame.shape[1], frame.shape[0]), (0, 0, 255), 6)
                else:
                    self.alarm_on = False
            else:
                # No face detected
                ear_value  = None
                self.closed_counter = 0
                self.alarm_on = False

            # ── YAWN DETECTION (mouth width ratio) ──
            if len(faces) > 0:
                fx, fy, fw, fh = faces[0]
                mouth_roi = gray[fy + fh//2 : fy+fh, fx : fx+fw]
                mouth_edges = cv2.Canny(mouth_roi, 50, 150)
                non_zero = np.count_nonzero(mouth_edges)
                mouth_ratio = non_zero / (mouth_roi.shape[0] * mouth_roi.shape[1] + 1)
                if mouth_ratio > 0.08:      # many edges = wide open mouth
                    self.total_yawns += 1 if self.total_yawns == 0 or \
                                        time.time() - getattr(self, '_last_yawn', 0) > 3 else 0
                    self._last_yawn = time.time()

            # ── UPDATE UI (must happen on main thread) ──
            self.root.after(0, self.update_ui, frame, ear_value, eye_closed)

            time.sleep(0.05)   # ~20 fps

    # ─────────────────────────────────────────
    def update_ui(self, frame, ear_value, eye_closed):
        """Update camera label and stat widgets on the main thread."""
        if not self.running:
            return

        # Convert frame for Tkinter
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img   = Image.fromarray(rgb)
        w     = self.cam_label.winfo_width()  or 680
        h     = self.cam_label.winfo_height() or 500
        img.thumbnail((w - 10, h - 10), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(img)
        self.cam_label.configure(image=tk_img, text="")
        self.cam_label.image = tk_img

        # Stats
        if ear_value is not None:
            self.ear_lbl.config(text=f"{ear_value:.2f}")
            if eye_closed:
                self.eye_lbl.config(text="CLOSED", fg="#f85149")
            else:
                self.eye_lbl.config(text="OPEN", fg="#3fb950")
        else:
            self.ear_lbl.config(text="No face")
            self.eye_lbl.config(text="—", fg="#3fb950")

        self.closed_lbl.config(text=str(self.closed_counter))
        self.blink_lbl.config(text=str(self.total_blinks))
        self.yawn_lbl.config(text=str(self.total_yawns))

        # Alert banner
        if self.alarm_on:
            self.draw_status("ALERT!", "#f85149")
            self.alert_banner.config(
                text="⚠  DROWSINESS DETECTED — PLEASE PULL OVER AND REST!  ⚠",
                bg="#da3633", fg="white"
            )
            if self.alert_var.get():
                self.root.bell()   # System beep
        else:
            self.draw_status("MONITORING", "#3fb950")
            self.alert_banner.config(text="", bg="#0d1117")

        # Status bar
        faces_msg = "Face detected" if ear_value is not None else "No face in frame"
        self.status_var.set(
            f"{faces_msg}  |  Closed frames: {self.closed_counter}/{CLOSED_FRAMES_LIMIT}"
            f"  |  Blinks: {self.total_blinks}  |  Yawns: {self.total_yawns}"
        )

    # ─────────────────────────────────────────
    def on_close(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.root.destroy()


# ── Entry Point ──
if __name__ == "__main__":
    root = tk.Tk()
    app  = DrowsinessDetectorApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
