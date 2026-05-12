"""
Fall Detection App — Simple UI
Run: python app.py
"""

from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from fall_detection.alert_display import AlertDisplay
from fall_detection.frame_capture import FrameCapture
from fall_detection.lstm_classifier import LSTMClassifier
from fall_detection.models import PredictionResult
from fall_detection.pose_estimator import PoseEstimator
from fall_detection.sequence_buffer import SequenceBuffer

MODEL_PATH  = "models/fall_detection_lstm.h5"
DISPLAY_W   = 700
DISPLAY_H   = 420
WINDOW_SIZE = 30
THRESHOLD   = 0.2
VOTE_WINDOW = 10  # majority vote over last N predictions


class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Fall Detection")
        self.root.resizable(False, False)
        self.root.configure(bg="#f0f0f0")

        self._video_path: str | None = None
        self._stop_event = threading.Event()

        self._build()

    def _build(self):
        # ── Title ──
        tk.Label(
            self.root, text="Fall Detection System",
            font=("Segoe UI", 14, "bold"), bg="#f0f0f0"
        ).pack(pady=(12, 4))

        # ── Video canvas ──
        self._canvas = tk.Canvas(
            self.root, width=DISPLAY_W, height=DISPLAY_H,
            bg="#222", highlightthickness=1, highlightbackground="#aaa"
        )
        self._canvas.pack(padx=16)
        self._canvas.create_text(
            DISPLAY_W // 2, DISPLAY_H // 2,
            text="No video loaded", fill="#888",
            font=("Segoe UI", 12)
        )

        # ── File label ──
        self._file_var = tk.StringVar(value="No file selected")
        tk.Label(
            self.root, textvariable=self._file_var,
            font=("Segoe UI", 9), bg="#f0f0f0", fg="#555"
        ).pack(pady=(6, 0))

        # ── Buttons ──
        btn_frame = tk.Frame(self.root, bg="#f0f0f0")
        btn_frame.pack(pady=8)

        tk.Button(
            btn_frame, text="Upload Video",
            command=self._upload, width=16,
            font=("Segoe UI", 10), bg="#4a90d9", fg="white",
            activebackground="#357abd", relief="flat", pady=6
        ).pack(side="left", padx=6)

        self._start_btn = tk.Button(
            btn_frame, text="Start Detection",
            command=self._start, width=16,
            font=("Segoe UI", 10), bg="#27ae60", fg="white",
            activebackground="#1e8449", relief="flat", pady=6,
            state="disabled"
        )
        self._start_btn.pack(side="left", padx=6)

        self._stop_btn = tk.Button(
            btn_frame, text="Stop",
            command=self._stop, width=10,
            font=("Segoe UI", 10), bg="#e74c3c", fg="white",
            activebackground="#c0392b", relief="flat", pady=6,
            state="disabled"
        )
        self._stop_btn.pack(side="left", padx=6)

        # ── Result label ──
        self._result_var = tk.StringVar(value="")
        self._result_lbl = tk.Label(
            self.root, textvariable=self._result_var,
            font=("Segoe UI", 13, "bold"), bg="#f0f0f0"
        )
        self._result_lbl.pack(pady=(2, 0))

        # ── Progress bar ──
        self._progress = ttk.Progressbar(
            self.root, mode="determinate", length=DISPLAY_W
        )
        self._progress.pack(padx=16, pady=(4, 12))

    # ── Actions ──────────────────────────────────────────────────────────────

    def _upload(self):
        path = filedialog.askopenfilename(
            title="Select Video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
        )
        if not path:
            return
        self._video_path = path
        self._file_var.set(os.path.basename(path))
        self._start_btn.config(state="normal")
        self._result_var.set("")
        self._progress["value"] = 0

        # Show first frame as thumbnail
        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        cap.release()
        if ok:
            self._draw(frame)

    def _start(self):
        if not self._video_path:
            return
        if not os.path.exists(MODEL_PATH):
            messagebox.showerror(
                "Model not found",
                f"Could not find:\n{MODEL_PATH}\n\nTrain the model first."
            )
            return

        self._stop_event.clear()
        self._start_btn.config(state="disabled")
        self._stop_btn.config(state="normal")
        self._result_var.set("Initializing...")
        self._result_lbl.config(fg="#555")
        self._progress["value"] = 0

        threading.Thread(target=self._detect, daemon=True).start()

    def _stop(self):
        self._stop_event.set()

    # ── Detection loop ────────────────────────────────────────────────────────

    def _detect(self):
        path = self._video_path

        # Total frames for progress
        cap_probe = cv2.VideoCapture(path)
        total = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        cap_probe.release()

        try:
            capture    = FrameCapture(path, DISPLAY_W, DISPLAY_H)
            estimator  = PoseEstimator()
            buffer     = SequenceBuffer(WINDOW_SIZE)
            classifier = LSTMClassifier(MODEL_PATH, THRESHOLD)
            display    = AlertDisplay()

            idx = 0
            none_count = 0
            kp_dim = 99  # x, y, z per landmark (33 landmarks × 3)
            last_valid_kp = np.zeros(kp_dim, dtype=np.float32)

            while not self._stop_event.is_set():
                ok, frame = capture.read()
                if not ok:
                    break

                idx += 1
                kp = estimator.extract_keypoints(frame)

                if kp is None:
                    buffer.append(last_valid_kp.copy())
                    none_count += 1
                else:
                    last_valid_kp = kp
                    buffer.append(kp)
                    none_count = 0

                if none_count >= WINDOW_SIZE:
                    result = PredictionResult("No person detected", 0.0, np.array([]))
                elif buffer.is_ready():
                    result = classifier.predict(buffer.get_sequence())
                else:
                    result = PredictionResult("Initializing...", 0.0, np.array([]))

                annotated = display.render(frame, result)
                pct = idx / total * 100

                self.root.after(0, self._update, annotated, result, pct)

            capture.release()
            estimator.close()

        except Exception as exc:
            err_msg = str(exc)
            self.root.after(0, lambda: messagebox.showerror("Error", err_msg))
        finally:
            self.root.after(0, self._done)

    def _update(self, frame: np.ndarray, result: PredictionResult, pct: float):
        self._draw(frame)
        self._progress["value"] = pct

        label = result.label
        if label == "FALL DETECTED":
            color = "#e74c3c"
        elif label == "NORMAL ACTIVITY":
            color = "#27ae60"
        elif label == "UNCERTAIN":
            color = "#e67e22"
        else:
            color = "#888"

        conf = f"  ({result.confidence*100:.0f}%)" if result.confidence > 0 else ""
        self._result_var.set(label + conf)
        self._result_lbl.config(fg=color)

    def _draw(self, frame: np.ndarray):
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img   = Image.fromarray(rgb).resize((DISPLAY_W, DISPLAY_H), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        self._canvas.create_image(0, 0, anchor="nw", image=photo)
        self._canvas._photo = photo  # prevent GC

    def _done(self):
        self._start_btn.config(state="normal")
        self._stop_btn.config(state="disabled")
        self._progress["value"] = 100


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
