# FairFace USB Webcam Demographic Analyzer

ระบบวิเคราะห์ข้อมูลประชากรจากใบหน้าบุคคลแบบเรียลไทม์ผ่านกล้อง USB Webcam โดยใช้โมเดล **FairFace (ResNet-34)** และ **YOLOv8-Face** ตรวจจับและจำแนกตามมาตรฐานทางการของ FairFace อย่างเคร่งครัด

---

## เกณฑ์มาตรฐานของ FairFace ที่ระบบรองรับ

### 1. Race / Ethnicity (7 กลุ่ม)
- `White`
- `Black`
- `Latino_Hispanic`
- `East Asian`
- `Southeast Asian`
- `Indian`
- `Middle Eastern`

### 2. Gender (2 เพศสภาพ)
- `Male`
- `Female`

### 3. Age Range (9 ช่วงอายุ)
- `0-2`
- `3-9`
- `10-19`
- `20-29`
- `30-39`
- `40-49`
- `50-59`
- `60-69`
- `70+`

---

## โครงสร้างโปรเจกต์
- `fairface_engine.py`: โมดูลหลักสำหรับตรวจจับใบหน้า (YOLOv8-Face) และส่งภาพเข้าสู่ ResNet-34 ของ FairFace พร้อมคำนวณ Softmax แยกทั้ง 3 คุณลักษณะ
- `fairface_realtime.py`: ระบบสตรีมภาพสดจาก USB Webcam พร้อม GUI แสดงกรอบ Bounding Box, ค่าความมั่นใจ (%) แบบเรียลไทม์
- `capture_analysis.py`: สคริปต์ถ่ายภาพนิ่งจากกล้อง/หรือรับไฟล์ภาพเข้ามาตรวจวิเคราะห์ และสร้างรายงานสรุป
- `models/`: โฟลเดอร์เก็บน้ำหนักโมเดล (`res34_fair_align_multi_7_20190809.pt`, `yolov8n-face.pt`)
- `run_fairface_webcam.bat`: ดับเบิลคลิกเพื่อเปิดระบบกล้องแบบเรียลไทม์ทันที
- `capture_face.bat`: ดับเบิลคลิกเพื่อดึงภาพจากกล้อง รอจนตรวจพบใบหน้า แล้ววิเคราะห์ผลสรุป

---

## การเปิดใช้งาน Conda Environment

สภาพแวดล้อม Conda ถูกสร้างไว้ในชื่อ **`fairface`** (Python 3.10)

```bash
conda activate fairface
```

---

## วิธีใช้งาน

### 1. เปิดกล้องแสดงผลแบบ Real-time (แนะนำ)
เปิด Terminal แล้วรัน:
```bash
conda activate fairface
python fairface_realtime.py --camera 0
```
หรือดับเบิลคลิกที่ไฟล์ `run_fairface_webcam.bat` (ไฟล์ bat จะ activate env `fairface` ให้อัตโนมัติ)
- **ปุ่มคีย์ลัดในหน้าต่างกล้อง:**
  - กด **`S`** หรือ **`SPACEBAR`**: บันทึกภาพ Snapshot และพิมพ์รายงานผลวิเคราะห์แบบละเอียดทุกเปอร์เซ็นต์ใน Terminal
  - กด **`Q`** หรือ **`ESC`**: ออกจากโปรแกรม

### 2. ถ่ายภาพนิ่งจากกล้องเพื่อวิเคราะห์ (Snapshot Mode)
```bash
conda activate fairface
python capture_analysis.py --camera 0 --wait-for-face
```
หรือดับเบิลคลิกที่ไฟล์ `capture_face.bat`

### 3. วิเคราะห์จากไฟล์รูปภาพ
```bash
conda activate fairface
python capture_analysis.py --image "path/to/image.jpg"
```
