import cv2
import time

def load_model():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    if face_cascade.empty():
        print(" Error loading Haar Cascade model")
        exit()

    return face_cascade

def start_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot access webcam")
        exit()
    return cap

def detect_faces():
    face_cascade = load_model()
    cap = start_camera()

    print(" Face Detection Started")
    print("Press 'q' to quit | Press 's' to capture image")

    prev_time = 0  

    while True:
        ret, frame = cap.read()
        if not ret:
            print(" Failed to grab frame")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        # Draw rectangles
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Face count
        cv2.putText(frame, f"Faces: {len(faces)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # FPS calculation
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
        prev_time = curr_time

        cv2.putText(frame, f"FPS: {int(fps)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        cv2.imshow("Face Detection System", frame)

        key = cv2.waitKey(1) & 0xFF

        # Press 's' to save image
        if key == ord('s'):
            filename = f"captured_{int(time.time())}.jpg"
            cv2.imwrite(filename, frame)
            print(f" Image saved as {filename}")

        # Press 'q' to quit
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_faces()
