from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import cv2
import numpy as np
import os
import tempfile
import base64

# ตั้งค่า environment variable ก่อนโหลด torch
os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '0'

import torch
from ultralytics import YOLO
from function.helper import get_thai_character, data_province, split_license_plate_and_province

import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# ตรวจสอบว่ามีไฟล์ model
if not os.path.exists('model/license_plate.pt'):
    logging.critical("❌ ไม่พบไฟล์ model/license_plate.pt")
    exit(1)
    
if not os.path.exists('model/data_plate.pt'):
    logging.critical("❌ ไม่พบไฟล์ model/data_plate.pt")
    exit(1)

logging.info("📦 Loading YOLO models...")

try:
    vehicle_model = YOLO("model/license_plate.pt")
    logging.info("✓ Loaded vehicle detection model")
except Exception as e:
    logging.critical(f"❌ Failed to load vehicle model: {e}", exc_info=True)
    exit(1)

try:
    plate_model = YOLO("model/data_plate.pt")
    logging.info("✓ Loaded plate detection model")
except Exception as e:
    logging.critical(f"❌ Failed to load plate model: {e}", exc_info=True)
    exit(1)

logging.info("✅ All models loaded successfully")

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}

def allowed_file(filename):
    """ตรวจสอบว่าเป็นไฟล์ภาพที่อนุญาตหรือไม่"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# (ฟังก์ชัน detect_license_plate_from_image และ split_license_plate_and_province เหมือนเดิม ไม่ต้องแก้ไข)
# ... ขออนุญาตย่อโค้ดส่วนนี้เพื่อความกระชับ ...
def detect_license_plate_from_image(image_array):
    """
    ฟังก์ชันตรวจจับป้ายทะเบียนจาก numpy array ของภาพ
    (ปรับปรุงให้เลือกจังหวัดที่มี Confidence สูงสุด และเพิ่ม Log การตรวจจับ)
    """
    try:
        # ตรวจจับรถยนต์
        vehicle_results = vehicle_model(image_array, conf=0.3)
        
        for result in vehicle_results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                car_roi = image_array[y1:y2, x1:x2]
                
                # ตรวจจับป้ายทะเบียน
                plate_results = plate_model(car_roi, conf=0.3)
                
                non_province_detections = []
                highest_conf_province = None
                max_province_conf = 0.0
                
                # --- ส่วนที่เพิ่มเข้ามา ---
                # เพิ่ม Log เพื่อบอกว่าเริ่มประมวลผลวัตถุบนป้ายทะเบียน
                logging.info("--- Analyzing detected objects on the license plate ---")
                # --- จบส่วนที่เพิ่มเข้ามา ---

                for plate in plate_results:
                    for plate_box in plate.boxes:
                        cls = int(plate_box.cls[0])
                        conf = float(plate_box.conf[0])
                        clsname = plate_model.names[cls]
                        px1, _, _, _ = map(int, plate_box.xyxy[0])

                      # --- ส่วนที่เปลี่ยนแปลง (สำคัญที่สุด) ---
                        # ตรวจสอบถ้า clsname ไม่ใช่ตัวเลข ให้แปลงเป็นอักษรไทยเพื่อแสดงผลใน Log
                        if clsname.isdigit():
                            display_name = f"'{clsname}'"
                        else:
                            thai_char = get_thai_character(clsname)
                            display_name = f"'{thai_char}' (from raw class: '{clsname}')"
                        
                        logging.info(f"  - Detected: {display_name}, Confidence: {conf:.4f}")
                        # --- จบส่วนที่เปลี่ยนแปลง ---

                        # ตรวจสอบว่าเป็นจังหวัดหรือไม่
                        if clsname in data_province:
                            if conf > max_province_conf:
                                max_province_conf = conf
                                highest_conf_province = clsname
                        else:
                            non_province_detections.append((px1, clsname))

                # จัดเรียงอักขระและตัวเลข
                non_province_detections.sort(key=lambda x: x[0])
                
                detected_classes = [name for x, name in non_province_detections]

                if highest_conf_province:
                    detected_classes.append(highest_conf_province)
                    # เพิ่ม Log เพื่อยืนยันจังหวัดที่ถูกเลือก
                    logging.info(f"-> Selected province: '{highest_conf_province}' (Conf: {max_province_conf:.4f})")


                combined_text = "".join([get_thai_character(val) for val in detected_classes])
                license_plate, province = split_license_plate_and_province(combined_text)
                
                return {
                    'success': True,
                    'license_plate': license_plate,
                    'province': province,
                    'detected_classes': detected_classes,
                    'combined_text': combined_text
                }

        logging.warning("No vehicle detected in the image.")
        return {'success': False, 'error': 'ไม่พบยานพาหนะในภาพ'}
        
    except Exception as e:
        logging.error(f"Error in detect_license_plate_from_image: {e}", exc_info=True)
        return {'success': False, 'error': str(e)}

def split_license_plate_and_province(text):
    # หาตำแหน่งของตัวเลขสุดท้าย
    last_number_index = len(text) - 1
    while last_number_index >= 0 and not text[last_number_index].isdigit():
        last_number_index -= 1
    # ตรวจสอบว่าได้เจอตัวเลขไหม
    if last_number_index >= 0:
        # แยกจังหวัด (ข้อความหลังตัวเลขสุดท้าย)
        province = text[last_number_index + 1:]
        # แยกส่วนทะเบียนรถ (ก่อนหน้าตัวเลขสุดท้าย)
        license_plate = text[:last_number_index + 1]
        return license_plate, province
    else:
        # --- ส่วนที่เพิ่มเข้ามา ---
        logging.warning(f"No digits found in combined_text: '{text}'")
        # --- จบส่วนที่เพิ่มเข้ามา ---
        return None, None
        
@app.route('/health', methods=['GET'])
def health_check():
    """ตรวจสอบสถานะของ API"""
    logging.info("Health check endpoint was called.")
    return jsonify({
        'status': 'healthy',
        'message': 'License Plate Detection API is running'
    })

@app.route('/detect', methods=['POST'])
def detect_license_plate():
    """
    API endpoint สำหรับตรวจจับป้ายทะเบียน
    รับไฟล์ภาพผ่าน form-data หรือ base64
    """
    try:
        logging.info("Received a new request for /detect")
        image_array = None
        
        if 'image' in request.files:
            file = request.files['image']
            
            if file.filename == '':
                logging.warning("No file selected in the request.")
                return jsonify({'success': False, 'error': 'ไม่มีไฟล์ที่เลือก'}), 400
            
            if file and allowed_file(file.filename):
                file_bytes = np.frombuffer(file.read(), np.uint8)
                image_array = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                
                if image_array is None:
                    logging.error(f"Could not decode image file: {file.filename}")
                    return jsonify({'success': False, 'error': 'ไม่สามารถอ่านไฟล์ภาพได้'}), 400
                
                logging.info(f"Successfully processed image file: {file.filename}")
            else:
                logging.warning(f"Invalid file type received: {file.filename}")
                return jsonify({'success': False, 'error': 'ประเภทไฟล์ไม่ถูกต้อง'}), 400
        
        else:
            logging.error("Request received without 'image' in form-data.")
            return jsonify({'success': False, 'error': 'กรุณาส่งภาพผ่าน form-data (key: image)'}), 400

        # ตรวจจับป้ายทะเบียน
        result = detect_license_plate_from_image(image_array)
        
        if result['success']:
            # เพิ่ม Log แสดงผลลัพธ์ที่ตรวจจับได้
            logging.info(f"Detection successful. Plate: {result['license_plate']}, Province: {result['province']}")
            return jsonify({
                'success': True,
                'data': {
                    'license_plate': result['license_plate'],
                    'province': result['province'],
                }
            })
        else:
            logging.error(f"Detection failed. Reason: {result.get('error')}")
            return jsonify({'success': False, 'error': result['error']}), 500
            
    except Exception as e:
        # --- ส่วนที่เพิ่มเข้ามา (สำคัญมาก) ---
        # บันทึก Error พร้อม Stack Trace ทั้งหมดลง Log
        logging.error(f"An unhandled exception occurred in /detect: {e}", exc_info=True)
        # --- จบส่วนที่เพิ่มเข้ามา ---
        return jsonify({'success': False, 'error': f'เกิดข้อผิดพลาด: {str(e)}'}), 500

@app.errorhandler(413)
def too_large(e):
    logging.warning(f"Request entity too large (413): {e}")
    return jsonify({'success': False, 'error': 'ไฟล์ใหญ่เกินไป (สูงสุด 16MB)'}), 413

@app.errorhandler(404)
def not_found(e):
    logging.info(f"Not found (404) for path: {request.path}")
    return jsonify({'success': False, 'error': 'ไม่พบ endpoint ที่ต้องการ'}), 404

@app.errorhandler(500)
def internal_error(e):
    logging.critical(f"Internal Server Error (500): {e}", exc_info=True)
    return jsonify({'success': False, 'error': 'เกิดข้อผิดพลาดภายในเซิร์ฟเวอร์'}), 500

if __name__ == '__main__':
    if not os.path.exists('model/license_plate.pt') or not os.path.exists('model/data_plate.pt'):
        # ใช้ logging.critical สำหรับ Error ที่ทำให้แอปเริ่มทำงานไม่ได้
        logging.critical("Model file not found. Please check files in model/ folder. Exiting.")
        exit(1)
    
    # เปลี่ยนจาก print() มาใช้ logging.info()
    logging.info("🚀 Starting License Plate Detection API...")
    logging.info("📋 Available endpoints:")
    logging.info("    GET  /health - API status check")
    logging.info("    POST /detect - Detect license plate from image file")
    
    # Port จะถูกกำหนดโดย Cloud Run ผ่าน Environment Variable `PORT`
    port = int(os.environ.get("PORT", 8080))
    app.run(host='0.0.0.0', port=port, debug=False) # ปิด debug mode บน production