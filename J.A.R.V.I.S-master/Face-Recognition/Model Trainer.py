
import cv2
import numpy as np
import os

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

SAMPLES_DIR = os.path.join(PROJECT_DIR, "samples")
TRAINER_DIR = os.path.join(BASE_DIR, "trainer")
MODEL_PATH = os.path.join(TRAINER_DIR, "trainer.yml")

os.makedirs(TRAINER_DIR, exist_ok=True)

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
ids = []

print("Loading your face samples...")

if not os.path.isdir(SAMPLES_DIR):
    raise FileNotFoundError(f"Samples folder not found: {SAMPLES_DIR}")

for filename in os.listdir(SAMPLES_DIR):
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    parts = filename.split(".")

    if len(parts) < 4 or parts[0] != "face":
        continue

    user_id = int(parts[1])
    image_path = os.path.join(SAMPLES_DIR, filename)

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        print(f"Skipping unreadable image: {filename}")
        continue

    # Keep all training images the same size
    image = cv2.resize(image, (200, 200))

    faces.append(image)
    ids.append(user_id)

if not faces:
    raise RuntimeError("No valid face samples found. Capture samples first.")

recognizer.train(faces, np.array(ids, dtype=np.int32))
recognizer.write(MODEL_PATH)

print(f"Training completed successfully!")
print(f"Total samples: {len(faces)}")
print(f"User IDs trained: {sorted(set(ids))}")
print(f"Model saved at: {MODEL_PATH}")
