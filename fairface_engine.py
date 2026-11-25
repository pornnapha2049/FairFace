import os
import cv2
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import torch.nn as nn
import numpy as np
from PIL import Image
from ultralytics import YOLO

# Standard FairFace Categories
RACE_LABELS = [
    'White',
    'Black',
    'Latino_Hispanic',
    'East Asian',
    'Southeast Asian',
    'Indian',
    'Middle Eastern'
]

GENDER_LABELS = [
    'Male',
    'Female'
]

AGE_LABELS = [
    '0-2',
    '3-9',
    '10-19',
    '20-29',
    '30-39',
    '40-49',
    '50-59',
    '60-69',
    '70+'
]

class FairFaceAnalyzer:
    def __init__(self, 
                 model_path=None, 
                 yolo_face_path=None, 
                 device=None,
                 face_conf=0.45,
                 padding_ratio=0.25):
        
        base_dir = os.path.dirname(os.path.abspath(__file__))
        if model_path is None:
            model_path = os.path.join(base_dir, 'models', 'res34_fair_align_multi_7_20190809.pt')
        if yolo_face_path is None:
            yolo_face_path = os.path.join(base_dir, 'models', 'yolov8n-face.pt')
            
        self.face_conf = face_conf
        self.padding_ratio = padding_ratio
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        # Initialize YOLOv8 face detector
        if not os.path.exists(yolo_face_path):
            self._download_yolo(yolo_face_path)
        self.detector = YOLO(yolo_face_path)
        
        # Initialize FairFace ResNet-34 model
        if not os.path.exists(model_path):
            self._download_fairface(model_path)
            
        self.model = models.resnet34(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, 18)
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        
        # Standard FairFace transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    @staticmethod
    def _download_fairface(dest_path):
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        print(f"[*] FairFace model not found at {dest_path}. Downloading from Hugging Face...")
        from huggingface_hub import hf_hub_download
        import shutil
        cached = hf_hub_download(repo_id='wmpscc/StyleGene', filename='res34_fair_align_multi_7_20190809.pt')
        shutil.copy(cached, dest_path)
        print("[+] FairFace model downloaded successfully.")

    @staticmethod
    def _download_yolo(dest_path):
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        print(f"[*] YOLO face model not found at {dest_path}. Downloading...")
        from huggingface_hub import hf_hub_download
        import shutil
        try:
            cached = hf_hub_download(repo_id='Bingsu/adetailer', filename='face_yolov8n.pt')
            shutil.copy(cached, dest_path)
            print("[+] YOLO face model downloaded successfully.")
        except Exception as e:
            raise FileNotFoundError(f"Could not auto-download YOLO model: {e}")

    def detect_faces(self, frame_bgr):
        """
        Detects faces in a BGR frame.
        Returns list of bounding boxes [(x1, y1, x2, y2, conf), ...]
        """
        results = self.detector(frame_bgr, conf=self.face_conf, verbose=False)
        boxes = []
        if len(results) > 0 and len(results[0].boxes) > 0:
            for b in results[0].boxes:
                coords = b.xyxy[0].cpu().numpy()
                conf = float(b.conf[0].cpu().numpy())
                boxes.append((int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3]), conf))
        return boxes

    def crop_face(self, frame_bgr, box):
        """
        Crops face with FairFace standard padding (padding_ratio=0.25).
        """
        h, w, _ = frame_bgr.shape
        x1, y1, x2, y2, conf = box
        bw = x2 - x1
        bh = y2 - y1
        
        pad_w = int(bw * self.padding_ratio)
        pad_h = int(bh * self.padding_ratio)
        
        cx1 = max(0, x1 - pad_w)
        cy1 = max(0, y1 - pad_h)
        cx2 = min(w, x2 + pad_w)
        cy2 = min(h, y2 + pad_h)
        
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        return crop, (cx1, cy1, cx2, cy2)

    def analyze_face(self, face_crop_bgr):
        """
        Runs FairFace demographic analysis on a cropped face.
        """
        if face_crop_bgr.size == 0:
            return None
            
        rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.model(tensor).squeeze(0).cpu().numpy()
            
        # Slices according to FairFace standard
        race_logits = logits[0:7]
        gender_logits = logits[7:9]
        age_logits = logits[9:18]
        
        race_probs = np.exp(race_logits) / np.sum(np.exp(race_logits))
        gender_probs = np.exp(gender_logits) / np.sum(np.exp(gender_logits))
        age_probs = np.exp(age_logits) / np.sum(np.exp(age_logits))
        
        r_idx = int(np.argmax(race_probs))
        g_idx = int(np.argmax(gender_probs))
        a_idx = int(np.argmax(age_probs))
        
        return {
            'race': {
                'prediction': RACE_LABELS[r_idx],
                'confidence': float(race_probs[r_idx]),
                'all_probabilities': {RACE_LABELS[i]: float(race_probs[i]) for i in range(len(RACE_LABELS))}
            },
            'gender': {
                'prediction': GENDER_LABELS[g_idx],
                'confidence': float(gender_probs[g_idx]),
                'all_probabilities': {GENDER_LABELS[i]: float(gender_probs[i]) for i in range(len(GENDER_LABELS))}
            },
            'age': {
                'prediction': AGE_LABELS[a_idx],
                'confidence': float(age_probs[a_idx]),
                'all_probabilities': {AGE_LABELS[i]: float(age_probs[i]) for i in range(len(AGE_LABELS))}
            }
        }

    def process_frame(self, frame_bgr):
        """
        Detects all faces in frame and analyzes demographic attributes.
        Returns list of dicts with box and predictions.
        """
        boxes = self.detect_faces(frame_bgr)
        results = []
        for box in boxes:
            crop, crop_box = self.crop_face(frame_bgr, box)
            analysis = self.analyze_face(crop)
            if analysis:
                results.append({
                    'detection_box': box,
                    'crop_box': crop_box,
                    'demographics': analysis
                })
        return results
