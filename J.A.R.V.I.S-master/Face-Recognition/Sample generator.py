
import cv2
import os

# Create samples folder automatically
os.makedirs("samples", exist_ok=True)

cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cam.set(3, 640)
cam.set(4, 480)

if not cam.isOpened():
    print("Error: Webcam not detected!")
    exit()

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

face_id = input("Enter your numeric user ID (use 1 for Mohit): ")

if not face_id.isdigit():
    print("Please enter a numeric ID.")
    cam.release()
    exit()

count = 0
print("Look at the camera. Capturing 50 face samples...")
print("Press ESC to stop.")

while True:
    ret, img = cam.read()

    if not ret:
        print("Cannot read webcam.")
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

        count += 1
        filename = f"samples/face.{face_id}.{count}.jpg"
        cv2.imwrite(filename, gray[y:y+h, x:x+w])

    cv2.putText(
        img, f"Samples: {count}/50",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 255, 0), 2
    )

    cv2.imshow("JARVIS - Face Registration", img)

    key = cv2.waitKey(100) & 0xff

    if key == 27 or count >= 50:
        break

print(f"Captured {count} face samples.")

cam.release()
cv2.destroyAllWindows()
