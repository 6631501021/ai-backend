import cv2
import time
import numpy as np # 🌟 เพิ่ม numpy สำหรับทำภาพให้คมชัด
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import sqlite3
from datetime import datetime

# ==========================================
# 1. ตั้งค่าระบบ & โหลดโมเดล
# ==========================================
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# พจนานุกรมแปลรหัส AI กลับเป็นภาษาไทย (อัปเดตแบบจัดเต็ม)
THAI_CLASS_MAP = {
    # 🔢 หมวดตัวเลข
    "0": "0", "1": "1", "2": "2", "3": "3", "4": "4",
    "5": "5", "6": "6", "7": "7", "8": "8", "9": "9",
    
    # 🔠 หมวดพยัญชนะ (A01 - A44)
    "A01": "ก", "A02": "ข", "A03": "ฃ", "A04": "ค", "A05": "ฅ",
    "A06": "ฆ", "A07": "ง", "A08": "จ", "A09": "ฉ", "A10": "ช",
    "A11": "ซ", "A12": "ฌ", "A13": "ญ", "A14": "ฎ", "A15": "ฏ",
    "A16": "ฐ", "A17": "ฑ", "A18": "ฒ", "A19": "ณ", "A20": "ด",
    "A21": "ต", "A22": "ถ", "A23": "ท", "A24": "ธ", "A25": "น",
    "A26": "บ", "A27": "ป", "A28": "ผ", "A29": "ฝ", "A30": "พ",
    "A31": "ฟ", "A32": "ภ", "A33": "ม", "A34": "ย", "A35": "ร",
    "A36": "ล", "A37": "ว", "A38": "ศ", "A39": "ษ", "A40": "ส",
    "A41": "ห", "A42": "ฬ", "A43": "อ", "A44": "ฮ",
    
    # 🏙️ หมวดจังหวัด (ตัวย่อ 3 ตัวอักษร)
    "ACR": "อำนาจเจริญ", "ATG": "อ่างทอง", "AYA": "อยุธยา",
    "BKK": "กรุงเทพมหานคร", "BKN": "บึงกาฬ", "BRM": "บุรีรัมย์", "BTG": "เบตง",
    "CBI": "ชลบุรี", "CCO": "ฉะเชิงเทรา", "CMI": "เชียงใหม่", "CNT": "ชัยนาท",
    "CPM": "ชัยภูมิ", "CPN": "ชุมพร", "CRI": "เชียงราย", "CTI": "จันทบุรี",
    "KBI": "กระบี่", "KKN": "ขอนแก่น", "KPT": "กำแพงเพชร", "KRI": "กาญจนบุรี",
    "KSN": "กาฬสินธุ์", "LEI": "เลย", "LPG": "ลำปาง", "LPN": "ลำพูน", "LRI": "ลพบุรี",
    "MDH": "มุกดาหาร", "MKM": "มหาสารคาม", "MSN": "แม่ฮ่องสอน",
    "NAN": "น่าน", "NBI": "นนทบุรี", "NBP": "หนองบัวลำภู", "NKI": "หนองคาย",
    "NMA": "นครราชสีมา", "NPM": "นครพนม", "NPT": "นครปฐม",
    "NSN": "นครสวรรค์", "NST": "นครศรีธรรมราช", "NYK": "นครนายก",
    "PBI": "เพชรบุรี", "PCT": "พิจิตร", "PKN": "ประจวบคีรีขันธ์", "PKT": "ภูเก็ต",
    "PLG": "พัทลุง", "PLK": "พิษณุโลก", "PNA": "พังงา", "PNB": "ปราจีนบุรี",
    "PRE": "แพร่", "PTE": "ปทุมธานี", "PTN": "ปัตตานี", "PYO": "พะเยา",
    "RBR": "ราชบุรี", "RET": "ร้อยเอ็ด", "RNG": "ระนอง", "RYG": "ระยอง",
    "SBR": "สระบุรี", "SKA": "สงขลา", "SKM": "สมุทรสงคราม", "SKN": "สกลนคร",
    "SKW": "สระแก้ว", "SNI": "สุราษฎร์ธานี", "SNK": "สมุทรสาคร", "SPB": "สุพรรณบุรี",
    "SPK": "สมุทรปราการ", "SRI": "สุรินทร์", "SSK": "ศรีสะเกษ", "STI": "สุโขทัย",
    "TAK": "ตาก", "TRG": "ตรัง", "TRT": "ตราด",
    "UBN": "อุบลราชธานี", "UDN": "อุดรธานี", "UTI": "อุทัยธานี", "UTT": "อุตรดิตถ์",
    "YLA": "ยะลา", "YST": "ยโสธร"
}

print("Loading All YOLO models for Presentation...")
helmet_model = YOLO("helmet_train1(3).pt")      # 🧠 จอ 1: ตรวจหมวก
moto_model = YOLO("yolov8n.pt")                 # 🏍️ จอ 2: ตรวจมอไซค์
plate_model = YOLO("licenseplate_train.pt")     # 🪧 จอ 3: ตรวจป้าย
char_model = YOLO("readingthai_train.pt")       # 🔠 จอ 3: อ่านตัวอักษร

# ตั้งค่าวิดีโอสำหรับแต่ละจอ
VIDEO_HELMET = "all test1.mp4"
VIDEO_MOTO = "helmet test2.mp4" 
VIDEO_PLATE = "Lisent plate test4.mp4" 

# ฐานข้อมูล (เก็บเฉพาะตอนอ่านป้ายได้)
conn = sqlite3.connect('violations.db', check_same_thread=False)
cursor = conn.cursor()
cursor.execute('''CREATE TABLE IF NOT EXISTS records (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, type TEXT, location TEXT, plate TEXT, confidence REAL)''')
conn.commit()

# ==========================================
# 📺 จอที่ 1: ระบบจับหมวกกันน็อกอย่างเดียว
# ==========================================
def generate_helmet():
    cap = cv2.VideoCapture(VIDEO_HELMET)
    while True:
        success, frame = cap.read()
        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        
        time.sleep(0.03) # ลดภาระเครื่อง
        frame = cv2.resize(frame, (640, int(frame.shape[0] * (640 / frame.shape[1]))))

        # สแกนเฉพาะหมวก
        results = helmet_model(frame, stream=True, verbose=False) 
        for r in results:
            for box in r.boxes:
                conf, cls = float(box.conf[0]), int(box.cls[0])
                class_name = helmet_model.names[cls]
                if conf > 0.30: # ความมั่นใจหมวก
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    color = (0, 0, 255) if "no" in class_name.lower() or "without" in class_name.lower() else (0, 255, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{class_name} {int(conf*100)}%", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# ==========================================
# 📺 จอที่ 2: ระบบจับรถมอเตอร์ไซค์อย่างเดียว
# ==========================================
def generate_moto():
    cap = cv2.VideoCapture(VIDEO_MOTO)
    while True:
        success, frame = cap.read()
        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        
        time.sleep(0.03)
        frame = cv2.resize(frame, (640, int(frame.shape[0] * (640 / frame.shape[1]))))

        # สแกนเฉพาะมอเตอร์ไซค์ (Class 3)
        moto_results = moto_model(frame, classes=[3], stream=True, verbose=False)
        for r in moto_results:
            for box in r.boxes:
                if float(box.conf[0]) > 0.40: 
                    mx1, my1, mx2, my2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (mx1, my1), (mx2, my2), (255, 150, 0), 2)
                    cv2.putText(frame, "Motorcycle", (mx1, my1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 150, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# ==========================================
# 📺 จอที่ 3: ระบบจับป้าย + อ่านตัวอักษรอย่างเดียว
# ==========================================
def generate_plate():
    cap = cv2.VideoCapture(VIDEO_PLATE)
    last_ocr_time, cooldown_time, last_recorded_plate = 0, 0, ""
    
    while True:
        success, frame = cap.read()
        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            last_recorded_plate = ""
            continue
        
        time.sleep(0.03)
        frame = cv2.resize(frame, (640, int(frame.shape[0] * (640 / frame.shape[1]))))

        # สแกนเฉพาะป้ายทะเบียน
        plate_results = plate_model(frame, stream=True, verbose=False)
        for r in plate_results:
            for box in r.boxes:
                if float(box.conf[0]) > 0.10: 
                    px1, py1, px2, py2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 0, 255), 2)
                    
                    # แกะตัวอักษรทันทีที่เจอป้าย
                    current_time = time.time()
                    if current_time - last_ocr_time > cooldown_time:
                        pad = 5
                        crop_y1, crop_y2 = max(0, py1 - pad), min(frame.shape[0], py2 + pad)
                        crop_x1, crop_x2 = max(0, px1 - pad), min(frame.shape[1], px2 + pad)
                        plate_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                        
                        if plate_crop.size > 0:
                            # 🌟 [อัปเกรด 1]: ซูมภาพ 2 เท่า และปรับให้คมชัดขึ้น
                            plate_crop = cv2.resize(plate_crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                            sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
                            plate_crop = cv2.filter2D(plate_crop, -1, sharpen_kernel)

                            # 🌟 บันทึกรูปลงในเครื่องเป็น debug_plate.jpg
                            cv2.imwrite("debug_plate.jpg", plate_crop)

                            # 🌟 ให้ AI อ่านจากไฟล์รูปที่เพิ่งบันทึกมาสดๆ ร้อนๆ
                            char_results = char_model("debug_plate.jpg", stream=False, verbose=False)
                            
                            # 🌟 [อัปเกรด 2]: กรองเอาเฉพาะตัวที่มั่นใจเกิน 0.45 
                            detected_chars = [(int(b.xyxy[0][0]), int(b.xyxy[0][1]), char_model.names[int(b.cls[0])]) 
                                              for res in char_results for b in res.boxes if float(b.conf[0]) > 0.45]
                            
                            if detected_chars:
                                # 🌟 [อัปเกรด 3]: เปลี่ยนการหาร 20 เป็น 40 เพื่อจัดกลุ่มบรรทัดบน-ล่างให้ฉลาดขึ้น
                                detected_chars.sort(key=lambda item: (item[1] // 40, item[0]))
                                
                                # แปลงโค้ดลับผ่าน THAI_CLASS_MAP ถ้ารหัสไหนไม่มีในดิกชันนารี ก็ให้โชว์รหัสเดิมไปก่อน
                                plate_text = "".join([THAI_CLASS_MAP.get(item[2], item[2]) for item in detected_chars]).strip()
                                last_ocr_time, cooldown_time = current_time, 1.0
                                
                                if plate_text and plate_text != last_recorded_plate:
                                    now_str = datetime.now().strftime("%H:%M:%S")
                                    try:
                                        cursor.execute('INSERT INTO records (timestamp, type, location, plate, confidence) VALUES (?, ?, ?, ?, ?)', 
                                                       (now_str, "ตรวจพบป้ายทะเบียน", "จุดคัดกรอง", plate_text, 1.0)) 
                                        conn.commit()
                                        last_recorded_plate = plate_text
                                        print(f"✅ อ่านป้ายได้: [{plate_text}]")
                                    except Exception: pass
                                
                                cv2.putText(frame, f"[{plate_text}]", (px1, py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# ==========================================
# 🔌 เปิดท่อ API ให้ฝั่งเว็บเรียกใช้แยกกัน 3 ท่อ
# ==========================================
@app.get("/video_helmet")
def video_helmet(): return StreamingResponse(generate_helmet(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/video_moto")
def video_moto(): return StreamingResponse(generate_moto(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/video_plate")
def video_plate(): return StreamingResponse(generate_plate(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/records")
def get_records():
    cursor.execute("SELECT * FROM records ORDER BY id DESC LIMIT 10")
    return [{"id": r[0], "timestamp": r[1], "type": r[2], "location": r[3], "plate": r[4], "confidence": r[5]} for r in cursor.fetchall()]