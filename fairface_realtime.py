import cv2
import time
import os
import argparse
from fairface_engine import FairFaceAnalyzer, RACE_LABELS, GENDER_LABELS, AGE_LABELS

def draw_hud(frame, results, fps):
    h, w, _ = frame.shape
    
    # Header bar
    cv2.rectangle(frame, (0, 0), (w, 40), (25, 25, 25), -1)
    title_text = f"FairFace Demographic Analyzer | FPS: {fps:.1f} | Faces: {len(results)}"
    cv2.putText(frame, title_text, (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    
    # Footer instructions
    cv2.rectangle(frame, (0, h - 30), (w, h), (25, 25, 25), -1)
    footer_text = "Press [S] or [SPACE] to Save & Print Analysis | [Q] or [ESC] to Exit"
    cv2.putText(frame, footer_text, (15, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    for i, res in enumerate(results):
        box = res['crop_box']
        demo = res['demographics']
        
        x1, y1, x2, y2 = box
        
        # Color based on gender
        gender_pred = demo['gender']['prediction']
        color = (255, 120, 0) if gender_pred == 'Male' else (180, 0, 255) # Blue-ish for Male, Pink/Magenta for Female
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Label texts
        race_str = f"Race: {demo['race']['prediction']} ({demo['race']['confidence']*100:.1f}%)"
        gender_str = f"Gender: {demo['gender']['prediction']} ({demo['gender']['confidence']*100:.1f}%)"
        age_str = f"Age: {demo['age']['prediction']} ({demo['age']['confidence']*100:.1f}%)"
        
        lines = [race_str, gender_str, age_str]
        
        # Calculate label background box
        font_scale = 0.55
        thickness = 1
        line_height = 20
        total_h = len(lines) * line_height + 10
        max_tw = 0
        for l in lines:
            tw, _ = cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
            if tw > max_tw:
                max_tw = tw
                
        bg_y1 = max(0, y1 - total_h)
        bg_y2 = y1 if y1 - total_h >= 0 else y1 + total_h
        
        cv2.rectangle(frame, (x1, bg_y1), (x1 + max_tw + 16, bg_y2), (20, 20, 20), -1)
        cv2.rectangle(frame, (x1, bg_y1), (x1 + max_tw + 16, bg_y2), color, 1)
        
        start_y = bg_y1 + 18
        for l_idx, line in enumerate(lines):
            # Give race yellow, gender cyan, age green
            txt_color = (0, 255, 255) if l_idx == 0 else ((255, 255, 255) if l_idx == 1 else (100, 255, 100))
            cv2.putText(frame, line, (x1 + 8, start_y + l_idx * line_height), 
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, txt_color, thickness, cv2.LINE_AA)

def print_detailed_report(results, frame_idx=0):
    print("\n" + "="*60)
    print(f" FAIRFACE DEMOGRAPHIC ANALYSIS REPORT (Snapshot #{frame_idx})")
    print("="*60)
    if not results:
        print(">> No face detected in this frame.")
        print("="*60 + "\n")
        return

    for idx, res in enumerate(results):
        demo = res['demographics']
        print(f"\n[ Face #{idx + 1} ]")
        print(f"1. Race / Ethnicity : {demo['race']['prediction']} (มั่นใจ {demo['race']['confidence']*100:.2f}%)")
        print("   รายละเอียดความน่าจะเป็นทุกกลุ่ม:")
        for r_name, r_p in demo['race']['all_probabilities'].items():
            print(f"     - {r_name:16s}: {r_p*100:5.2f}%")
            
        print(f"\n2. Gender           : {demo['gender']['prediction']} (มั่นใจ {demo['gender']['confidence']*100:.2f}%)")
        print("   รายละเอียดความน่าจะเป็น:")
        for g_name, g_p in demo['gender']['all_probabilities'].items():
            print(f"     - {g_name:16s}: {g_p*100:5.2f}%")
            
        print(f"\n3. Age Range        : {demo['age']['prediction']} (มั่นใจ {demo['age']['confidence']*100:.2f}%)")
        print("   รายละเอียดความน่าจะเป็นทุกช่วงอายุ:")
        for a_name, a_p in demo['age']['all_probabilities'].items():
            print(f"     - {a_name:16s}: {a_p*100:5.2f}%")
    print("="*60 + "\n")

def main():
    parser = argparse.ArgumentParser(description="FairFace Real-time Webcam Demographic Analyzer")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Camera width")
    parser.add_argument("--height", type=int, default=720, help="Camera height")
    parser.add_argument("--conf", type=float, default=0.45, help="Face detection confidence threshold")
    args = parser.parse_args()

    print("[*] Initializing FairFace Analyzer and YOLOv8 Face Detector...")
    analyzer = FairFaceAnalyzer(face_conf=args.conf)
    print(f"[*] Loaded successfully on device: {analyzer.device}")

    print(f"[*] Opening Camera {args.camera}...")
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) # Use DirectShow for Windows for fast startup
    if not cap.isOpened():
        print(f"[!] Warning: DirectShow failed, trying default backend...")
        cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera {args.camera}. Please check USB connection.")
        return

    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    window_name = "FairFace Webcam Demographic Analysis (USB Camera)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 640)

    print("[*] Camera stream started. Press 'q' or 'ESC' to exit, 's' to save snapshot and print report.")
    
    fps_time = time.time()
    fps = 0.0
    frame_count = 0
    snapshot_idx = 1
    
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshots")
    os.makedirs(output_dir, exist_ok=True)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[!] Failed to grab frame.")
                time.sleep(0.05)
                continue

            frame_count += 1
            curr_time = time.time()
            elapsed = curr_time - fps_time
            if elapsed >= 0.5:
                fps = frame_count / elapsed
                frame_count = 0
                fps_time = curr_time

            # Perform detection & FairFace analysis
            results = analyzer.process_frame(frame)

            # Draw HUD & bounding boxes
            display_frame = frame.copy()
            draw_hud(display_frame, results, fps)

            cv2.imshow(window_name, display_frame)
            key = cv2.waitKey(1) & 0xFF

            # 'q' or ESC to quit
            if key == ord('q') or key == 27:
                break
            # 's' or space to save and print report
            elif key == ord('s') or key == 32:
                filename = os.path.join(output_dir, f"fairface_snap_{snapshot_idx}.jpg")
                cv2.imwrite(filename, display_frame)
                print(f"\n[+] Snapshot saved to: {filename}")
                print_detailed_report(results, snapshot_idx)
                snapshot_idx += 1

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[*] Webcam released and application closed.")

if __name__ == "__main__":
    main()
