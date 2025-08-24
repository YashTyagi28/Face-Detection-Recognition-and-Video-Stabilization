from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1
import cv2
import torch
import numpy as np
import pickle
from vidstab import VidStab

# Load models
face_detector = YOLO('models/yolov8n-face-lindevs.pt')
facenet = InceptionResnetV1(pretrained='vggface2').eval()

# Load face database
with open('face_database.pkl', 'rb') as f:
    database = pickle.load(f)

# Initialize video stabilizer
stabilizer = VidStab()

# Open webcam
cap = cv2.VideoCapture(0)

# Create named windows and set positions (optional)
cv2.namedWindow('Original', cv2.WINDOW_NORMAL)
cv2.namedWindow('Stabilized + Recognition', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Original', 640, 480)
cv2.resizeWindow('Stabilized + Recognition', 640, 480)
cv2.moveWindow('Original', 100, 100)
cv2.moveWindow('Stabilized + Recognition', 800, 100)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Show original frame
    cv2.imshow('Original', frame)

    # Stabilize the frame
    stabilized_frame = stabilizer.stabilize_frame(input_frame=frame, smoothing_window=30)

    # Use stabilized frame if available, else fallback to original
    if stabilized_frame is not None and stabilized_frame.sum() > 0:
        process_frame = stabilized_frame.copy()
    else:
        process_frame = frame.copy()

    results = face_detector.predict(process_frame, conf=0.5)

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        face_img = process_frame[y1:y2, x1:x2]

        # Preprocess for FaceNet
        face_img_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        face_img_resized = cv2.resize(face_img_rgb, (160, 160))
        face_tensor = torch.tensor(face_img_resized).permute(2,0,1).float()
        face_tensor = (face_tensor - 127.5) / 128.0

        with torch.no_grad():
            embedding = facenet(face_tensor.unsqueeze(0)).numpy()

        # Compare with database
        min_dist = float('inf')
        identity = "Unknown"
        for name, db_embedding in database.items():
            dist = np.linalg.norm(embedding - db_embedding)
            if dist < min_dist:
                min_dist = dist
                identity = name if dist < 0.7 else "Unknown"

        # Draw bounding box and label
        cv2.rectangle(process_frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(process_frame, identity, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow('Stabilized + Recognition', process_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
