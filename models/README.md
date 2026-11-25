# Models Directory

โมเดลที่ใช้งานในโปรเจกต์นี้:
1. `res34_fair_align_multi_7_20190809.pt`: โมเดล FairFace ResNet-34 มาตรฐาน 18 classes (Race 7, Gender 2, Age 9)
2. `yolov8n-face.pt`: โมเดล YOLOv8 Face Detection สำหรับตรวจจับใบหน้าแบบเรียลไทม์

> **หมายเหตุ:** หากยังไม่มีไฟล์โมเดลในโฟลเดอร์นี้ ระบบใน `fairface_engine.py` จะทำการดาวน์โหลดไฟล์น้ำหนักโมเดลจาก Hugging Face ให้โดยอัตโนมัติเมื่อรันโปรแกรมครั้งแรก
