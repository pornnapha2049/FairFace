import cv2
import time
import os
import argparse
import json
from fairface_engine import FairFaceAnalyzer, RACE_LABELS, GENDER_LABELS, AGE_LABELS

def format_demographic_output(results, image_path=None):
    output_lines = []
    output_lines.append("=" * 65)
    output_lines.append("     รายงานผลการวิเคราะห์ข้อมูลประชากรด้วยโมเดล FairFace")
    output_lines.append("=" * 65)
    if image_path:
        output_lines.append(f"ไฟล์ภาพ: {image_path}")
    output_lines.append(f"จำนวนใบหน้าที่ตรวจพบ: {len(results)} คน")
    output_lines.append("-" * 65)

    if len(results) == 0:
        output_lines.append("ไม่พบใบหน้าบุคคลในภาพ กรุณาหันหน้าเข้าหากล้องและให้อยู่ในบริเวณที่มีแสงสว่างเพียงพอ")
        output_lines.append("=" * 65)
        return "\n".join(output_lines)

    for i, res in enumerate(results):
        box = res['crop_box']
        demo = res['demographics']
        
        race_pred = demo['race']['prediction']
        race_conf = demo['race']['confidence'] * 100
        
        gender_pred = demo['gender']['prediction']
        gender_conf = demo['gender']['confidence'] * 100
        
        age_pred = demo['age']['prediction']
        age_conf = demo['age']['confidence'] * 100

        output_lines.append(f"\n[ บุคคลที่ {i + 1} ] (พิกัดใบหน้า Bounding Box: {box})")
        output_lines.append(f"1. Race / Ethnicity (เชื้อชาติ/กลุ่มประชากร):")
        output_lines.append(f"   -> ผลการจัดกลุ่ม: **{race_pred}** (ความมั่นใจ {race_conf:.2f}%)")
        output_lines.append("   ตารางแจกแจงความน่าจะเป็น (ทั้ง 7 กลุ่มตามมาตรฐาน FairFace):")
        for r_name in RACE_LABELS:
            prob = demo['race']['all_probabilities'][r_name] * 100
            mark = " [X]" if r_name == race_pred else "    "
            output_lines.append(f"     {mark} {r_name:<16}: {prob:6.2f}%")

        output_lines.append(f"\n2. Gender (เพศสภาพ):")
        output_lines.append(f"   -> ผลการจัดกลุ่ม: **{gender_pred}** (ความมั่นใจ {gender_conf:.2f}%)")
        output_lines.append("   ตารางแจกแจงความน่าจะเป็น (ตามมาตรฐาน FairFace):")
        for g_name in GENDER_LABELS:
            prob = demo['gender']['all_probabilities'][g_name] * 100
            mark = " [X]" if g_name == gender_pred else "    "
            output_lines.append(f"     {mark} {g_name:<16}: {prob:6.2f}%")

        output_lines.append(f"\n3. Age Range (ช่วงอายุ):")
        output_lines.append(f"   -> ผลการจัดกลุ่ม: **{age_pred}** (ความมั่นใจ {age_conf:.2f}%)")
        output_lines.append("   ตารางแจกแจงความน่าจะเป็น (ทั้ง 9 ช่วงอายุตามมาตรฐาน FairFace):")
        for a_name in AGE_LABELS:
            prob = demo['age']['all_probabilities'][a_name] * 100
            mark = " [X]" if a_name == age_pred else "    "
            output_lines.append(f"     {mark} {a_name:<16}: {prob:6.2f}%")
            
        output_lines.append("-" * 65)

    output_lines.append("=" * 65)
    return "\n".join(output_lines)

def draw_annotations(frame, results):
    annotated = frame.copy()
    for res in results:
        box = res['crop_box']
        demo = res['demographics']
        x1, y1, x2, y2 = box
        
        gender = demo['gender']['prediction']
        color = (255, 120, 0) if gender == 'Male' else (180, 0, 255)
        
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        
        race_str = f"Race: {demo['race']['prediction']} ({demo['race']['confidence']*100:.1f}%)"
        gender_str = f"Gender: {demo['gender']['prediction']} ({demo['gender']['confidence']*100:.1f}%)"
        age_str = f"Age: {demo['age']['prediction']} ({demo['age']['confidence']*100:.1f}%)"
        lines = [race_str, gender_str, age_str]
        
        font_scale = 0.5
        thickness = 1
        line_height = 18
        total_h = len(lines) * line_height + 8
        max_tw = max([cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0][0] for l in lines])
        
        bg_y1 = max(0, y1 - total_h)
        bg_y2 = y1 if y1 - total_h >= 0 else y1 + total_h
        cv2.rectangle(annotated, (x1, bg_y1), (x1 + max_tw + 12, bg_y2), (20, 20, 20), -1)
        
        for l_idx, line in enumerate(lines):
            txt_color = (0, 255, 255) if l_idx == 0 else ((255, 255, 255) if l_idx == 1 else (100, 255, 100))
            cv2.putText(annotated, line, (x1 + 6, bg_y1 + 14 + l_idx * line_height),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, txt_color, thickness, cv2.LINE_AA)
                        
    return annotated

def main():
    parser = argparse.ArgumentParser(description="Capture webcam frame and run FairFace analysis")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--image", type=str, default=None, help="Optional image path to analyze instead of camera")
    parser.add_argument("--warmup-frames", type=int, default=20, help="Frames to read for camera exposure warm-up")
    parser.add_argument("--wait-for-face", action="store_true", help="Keep reading webcam until a face is detected (up to timeout)")
    parser.add_argument("--timeout", type=int, default=15, help="Timeout in seconds when waiting for face")
    args = parser.parse_args()

    analyzer = FairFaceAnalyzer()
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)

    if args.image:
        if not os.path.exists(args.image):
            print(f"[ERROR] Image not found: {args.image}")
            return
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"[ERROR] Could not decode image: {args.image}")
            return
        results = analyzer.process_frame(frame)
        report = format_demographic_output(results, args.image)
        print(report)
        annotated = draw_annotations(frame, results)
        out_path = os.path.join(output_dir, "analysis_result.jpg")
        cv2.imwrite(out_path, annotated)
        print(f"\n[+] บันทึกภาพผลการวิเคราะห์พร้อมกรอบที่: {out_path}")
        return

    # Camera mode
    print(f"[*] เปิดกล้อง USB Webcam (Camera index {args.camera})...")
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        print(f"[ERROR] ไม่สามารถเชื่อมต่อกล้อง index {args.camera} ได้")
        return

    # Set preferred resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print(f"[*] กำลังปรับสมดุลแสงและเซ็นเซอร์กล้อง ({args.warmup_frames} frames)...")
    for _ in range(args.warmup_frames):
        cap.read()
        time.sleep(0.03)

    frame = None
    results = []

    if args.wait_for_face:
        print(f"[*] กำลังตรวจหาใบหน้าบุคคล (รอสูงสุด {args.timeout} วินาที)...")
        start_time = time.time()
        while time.time() - start_time < args.timeout:
            ret, temp_frame = cap.read()
            if not ret or temp_frame is None:
                continue
            res = analyzer.process_frame(temp_frame)
            if len(res) > 0:
                frame = temp_frame
                results = res
                print(f"[+] ตรวจพบใบหน้าบุคคล ({len(results)} คน) สำเร็จ!")
                break
            time.sleep(0.1)

    if frame is None:
        # Fallback to current frame
        ret, frame = cap.read()
        if ret and frame is not None:
            results = analyzer.process_frame(frame)

    cap.release()

    if frame is None:
        print("[ERROR] ไม่สามารถจับภาพจากกล้องได้")
        return

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    raw_path = os.path.join(output_dir, f"capture_{timestamp}_raw.jpg")
    annotated_path = os.path.join(output_dir, f"capture_{timestamp}_annotated.jpg")
    json_path = os.path.join(output_dir, f"capture_{timestamp}_data.json")

    cv2.imwrite(raw_path, frame)
    annotated = draw_annotations(frame, results)
    cv2.imwrite(annotated_path, annotated)

    # Save JSON data
    serializable_results = []
    for r in results:
        serializable_results.append({
            'box': list(map(int, r['crop_box'])),
            'demographics': r['demographics']
        })
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, ensure_ascii=False, indent=2)

    report = format_demographic_output(results, raw_path)
    print(report)
    print(f"\n[+] บันทึกภาพต้นฉบับ: {raw_path}")
    print(f"[+] บันทึกภาพผลลัพธ์พร้อมตีกรอบ: {annotated_path}")
    print(f"[+] บันทึกข้อมูล JSON: {json_path}")

if __name__ == "__main__":
    main()
