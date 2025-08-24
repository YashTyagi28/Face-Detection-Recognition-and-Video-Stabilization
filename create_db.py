from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1
import cv2
import os
import torch
import numpy as np

# Initialize models
face_detector = YOLO('models/yolov8n-face-lindevs.pt')
facenet = InceptionResnetV1(pretrained='vggface2').eval()

# Configure paths
DATASET_DIR = 'datasets'
DATABASE_PATH = 'face_database.pkl'

database = {}

for person_name in os.listdir(DATASET_DIR):
    person_dir = os.path.join(DATASET_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue
    embeddings = []
    for img_file in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_file)
        
        # Detect face
        img = cv2.imread(img_path)
        results = face_detector.predict(img, conf=0.5)
        
        if len(results[0].boxes) == 0:
            print(f"No face detected in {img_path}")
            continue
            
        # Get largest face (assuming single person per image)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        best_idx = np.argmax(areas)
        
        x1, y1, x2, y2 = map(int, boxes[best_idx])
        face_img = img[y1:y2, x1:x2]
        
        # Preprocess for FaceNet
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        face_img = cv2.resize(face_img, (160, 160))
        face_tensor = torch.tensor(face_img).permute(2,0,1).float()
        face_tensor = (face_tensor - 127.5) / 128.0  # FaceNet normalization
        
        # Get embedding
        with torch.no_grad():
            embedding = facenet(face_tensor.unsqueeze(0))
        
        embeddings.append(embedding.numpy())
    
    if embeddings:
        # Average embeddings for better stability
        avg_embedding = np.mean(embeddings, axis=0)
        database[person_name] = avg_embedding
        print(f"Added {len(embeddings)} embeddings for {person_name}")

# Save database
import pickle
with open(DATABASE_PATH, 'wb') as f:
    pickle.dump(database, f)
print(f"Database saved to {DATABASE_PATH}")
