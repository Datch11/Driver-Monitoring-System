
"""
Driver Monitoring System V7 - Production Ready Architecture
Hệ thống giám sát tài xế phiên bản thương mại
- OOP Design: Modular, dễ bảo trì
- Logging: Ghi log chuyên nghiệp
- Error Handling: Xử lý lỗi toàn diện
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import time
import threading
import pygame
import logging
from ultralytics import YOLO
from collections import deque
from datetime import datetime
import os

# ==========================================
# MODULE 1: CONFIGURATION & LOGGING
# ==========================================

class DMSConfig:
    """
    Quản lý toàn bộ cấu hình hệ thống
    - Tập trung tất cả tham số vào 1 class
    - Dễ dàng chuyển sang load từ YAML/JSON sau này
    """
    def __init__(self):
        # === SYSTEM SETTINGS ===
        self.CAMERA_ID = 0              # ID camera (0 = webcam mặc định)
        self.DEBUG_MODE = True          # Bật/tắt debug mode
        self.LOG_DIR = "logs"           # Thư mục lưu log files
        
        # === DETECTION MODEL ===
        self.YOLO_MODEL_PATH = "checkpoint/bestfull_n.pt"  # Đường dẫn model YOLO
        self.YOLO_SKIP_FRAMES = 3       # Chạy YOLO mỗi 3 frames (tối ưu FPS)
        
        # Ngưỡng confidence cho từng class (càng cao càng chặt)
        self.CONF_THRESHOLDS = {
            "close eyes": 0.3,      # Mắt nhắm
            "yawn": 0.6,            # Ngáp
            "using iphone": 0.5,    # Dùng điện thoại
            "smoking": 0.55,        # Hút thuốc
            "seat belt": 0.5,       # Dây an toàn
            "drinking": 0.5         # Uống nước
        }
        
        # Các class nguy hiểm (trigger cảnh báo)
        self.DANGEROUS_CLASSES = [
            "close eyes", "yawn", "using iphone", "smoking", "drinking"
        ]
        
        # === THRESHOLDS ===
        self.EAR_THRESHOLD = 0.20           # Ngưỡng EAR (mắt nhắm nếu < 0.20)
        self.ALERTNESS_THRESHOLD = 50.0     # Ngưỡng điểm cảnh báo (0-50)
        self.CHARGE_RATE = 15.0             # Tốc độ tăng điểm khi nguy hiểm
        self.DECAY_RATE = 10.0              # Tốc độ giảm điểm khi an toàn
        
        # === RESOURCES ===
        self.ALERT_SOUND_PATH = "alert_sound.wav"  # File âm thanh cảnh báo


class DMSLogger:
    """
    Hệ thống ghi log chuyên nghiệp
    - Ghi vào file + console đồng thời
    - Tự động tạo file log với timestamp
    - Phục vụ debug và blackbox
    """
    @staticmethod
    def setup(log_dir):
        """
        Khởi tạo logging system
        Args:
            log_dir: Thư mục chứa log files
        Returns:
            logger: Logger object
        """
        # Tạo thư mục logs nếu chưa có
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        # Tạo tên file log với timestamp: dms_log_20251201_105500.txt
        log_filename = f"{log_dir}/dms_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        # Cấu hình logging
        logging.basicConfig(
            level=logging.INFO,  # Mức độ: DEBUG < INFO < WARNING < ERROR < CRITICAL
            format='%(asctime)s - %(levelname)s - %(message)s',  # Format: thời gian - level - message
            handlers=[
                logging.FileHandler(log_filename),  # Ghi vào file
                logging.StreamHandler()             # Hiện ra console
            ]
        )
        return logging.getLogger("DMS_CORE")  # Tạo logger với tên "DMS_CORE"


# ==========================================
# MODULE 2: AUDIO ALERT SYSTEM
# ==========================================

class AlertSystem:
    """
    Hệ thống cảnh báo âm thanh
    - Phát âm thanh trong thread riêng (không block main loop)
    - Tránh chồng âm thanh bằng flag alarm_active
    - Tự động timeout sau 3 giây
    """
    def __init__(self, sound_path, logger):
        """
        Args:
            sound_path: Đường dẫn file âm thanh (.wav)
            logger: Logger object để ghi log
        """
        self.logger = logger
        self.sound_path = sound_path
        self.alarm_active = False  # Flag: đang phát âm thanh hay không
        self._init_mixer()

    def _init_mixer(self):
        """Khởi tạo pygame mixer (audio engine)"""
        try:
            pygame.mixer.init()
            self.logger.info("Audio system initialized.")
        except Exception as e:
            self.logger.error(f"Audio init failed: {e}")

    def trigger_alarm(self):
        """
        Kích hoạt cảnh báo âm thanh
        - Kiểm tra alarm_active để tránh spam
        - Tạo thread mới để phát âm thanh
        """
        if self.alarm_active:
            return  # Đang phát rồi thì bỏ qua
        
        self.alarm_active = True
        # Tạo thread daemon (tự động tắt khi app tắt)
        t = threading.Thread(target=self._play_sound_thread)
        t.daemon = True
        t.start()
        self.logger.warning("ALARM TRIGGERED!")

    def _play_sound_thread(self):
        """
        Thread riêng để phát âm thanh
        - Không block main loop
        - Timeout sau 3 giây
        """
        try:
            if not pygame.mixer.get_init(): 
                return
            
            pygame.mixer.music.load(self.sound_path)
            pygame.mixer.music.play()
            
            # Chờ âm thanh chạy xong hoặc timeout 3s
            start_wait = time.time()
            while pygame.mixer.music.get_busy():
                if time.time() - start_wait > 3.0: 
                    break
                time.sleep(0.1)
            
            pygame.mixer.music.stop()
        except Exception as e:
            self.logger.error(f"Error playing sound: {e}")
        finally:
            self.alarm_active = False  # Reset flag


# ==========================================
# MODULE 3: PERCEPTION ENGINE (AI)
# ==========================================

class FaceAnalyzer:
    """
    Phân tích khuôn mặt bằng MediaPipe
    - Detect 468 landmarks
    - Tính EAR (Eye Aspect Ratio) → phát hiện mắt nhắm
    - Tính Head Pose (Pitch/Yaw) → phát hiện quay đầu
    """
    def __init__(self, width, height):
        """
        Args:
            width, height: Kích thước frame camera
        """
        # Khởi tạo MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,        # Video mode (không phải ảnh tĩnh)
            max_num_faces=1,                # Chỉ detect 1 mặt
            refine_landmarks=True,          # Landmarks chi tiết hơn
            min_detection_confidence=0.5    # Ngưỡng confidence
        )
        
        self.width = width
        self.height = height
        
        # 3D Model Points (6 điểm chuẩn trên khuôn mặt 3D)
        # Dùng để tính Head Pose với solvePnP
        self.model_points = np.array([
            (0.0, 0.0, 0.0),           # Mũi
            (0.0, -330.0, -65.0),      # Cằm
            (-225.0, 170.0, -135.0),   # Mắt trái
            (225.0, 170.0, -135.0),    # Mắt phải
            (-150.0, -150.0, -125.0),  # Miệng trái
            (150.0, -150.0, -125.0)    # Miệng phải
        ])
        
        # Camera matrix (ma trận nội tại camera)
        focal_length = width
        center = (width / 2, height / 2)
        self.camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype="double")

    def process(self, rgb_frame):
        """
        Xử lý 1 frame
        Args:
            rgb_frame: Frame RGB (đã convert từ BGR)
        Returns:
            dict: {
                "landmarks_detected": bool,
                "direction": str,  # "Front"/"Left"/"Right"/"Up"/"Down"
                "ear": float,      # Eye Aspect Ratio
                "landmarks": list  # 468 điểm
            }
        """
        results = self.face_mesh.process(rgb_frame)
        
        # Khởi tạo data mặc định
        data = {
            "landmarks_detected": False,
            "direction": "Unknown",
            "ear": 0.0,
            "landmarks": None
        }

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            data["landmarks_detected"] = True
            data["landmarks"] = landmarks
            
            # 1. Tính EAR (Eye Aspect Ratio)
            ear_left = self._calculate_ear(landmarks, [33, 133, 160, 144, 158, 153])
            ear_right = self._calculate_ear(landmarks, [362, 263, 385, 380, 387, 373])
            data["ear"] = (ear_left + ear_right) / 2.0
            
            # 2. Tính Head Pose
            data["direction"] = self._calculate_pose(landmarks)
            
        return data

    def _calculate_ear(self, landmarks, indices):
        try:
            pts = [(landmarks[i].x * self.width, landmarks[i].y * self.height) for i in indices]
            d_v1 = math.hypot(pts[2][0] - pts[3][0], pts[2][1] - pts[3][1])
            d_v2 = math.hypot(pts[4][0] - pts[5][0], pts[4][1] - pts[5][1])
            d_h = math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1])
            return (d_v1 + d_v2) / (2.0 * d_h)
        except:
            return 0.0

    def _calculate_pose(self, landmarks):
        image_points = np.array([
            (landmarks[4].x * self.width, landmarks[4].y * self.height),
            (landmarks[152].x * self.width, landmarks[152].y * self.height),
            (landmarks[33].x * self.width, landmarks[33].y * self.height),
            (landmarks[263].x * self.width, landmarks[263].y * self.height),
            (landmarks[61].x * self.width, landmarks[61].y * self.height),
            (landmarks[291].x * self.width, landmarks[291].y * self.height)
        ], dtype="double")
        
        # Tính rotation vector và translation vector
        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points, image_points, self.camera_matrix, None, 
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        
        # Chuyển rotation vector → rotation matrix
        rmat, _ = cv2.Rodrigues(rotation_vector)
        
        # Decompose để lấy góc Euler
        _, _, _, _, _, _, euler_angle = cv2.decomposeProjectionMatrix(
            np.concatenate((rmat, translation_vector), axis=1)
        )
        
        # lấy pitch, yaw
        pitch, yaw = [math.radians(_[0]) for _ in euler_angle][:2]
        pitch = math.degrees(math.asin(math.sin(pitch)))
        yaw = math.degrees(math.asin(math.sin(yaw)))

        if yaw > 40: return "Right"
        if yaw < -40: return "Left"
        if pitch > 30: return "Up"
        if pitch < -30: return "Down"
        return "Front"   

class ObjectDetector:
    """
    Wrapper cho YOLO model
    - Load model
    - Detect objects
    - Lọc theo confidence threshold tùy chỉnh
    """
    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        self.model = None
        self.load_model()

    def load_model(self):
        try:
            self.logger.info(f"Loading YOLO model from {self.config.YOLO_MODEL_PATH}...")
            self.model = YOLO(self.config.YOLO_MODEL_PATH)
            self.logger.info("YOLO model loaded successfully.")
        except Exception as e:
            self.logger.critical(f"Failed to load YOLO model: {e}")    

    def detect(self, frame):
        if not self.model:
            return [], None
        
        # Chạy YOLO
        results = self.model(frame, verbose=False)
        detections = []

        if results:
            yolo_results = results[0]

            for box in yolo_results.boxes.data.tolist():
                x1, y1, x2, y2, score, class_id = box
                class_name = yolo_results.names[int(class_id)].lower()

                # Lấy ngưỡng confidence tùy chỉnh
                thresh = self.config.CONF_THRESHOLDS.get(class_name, 0.5)
                
                # Chỉ giữ lại detection có score >= threshold
                if score >= thresh:
                    detections.append((
                        class_name, 
                        score, 
                        (int(x1), int(y1), int(x2), int(y2))
                    ))
            
            return detections, yolo_results
        
        return [], None

# ==========================================
# MODULE 4: MAIN APPLICATION CONTROLLER
# ==========================================
class DriverMonitorApp:
    """
    Controller chính của ứng dụng
    - Quản lý camera
    - Điều phối các module (YOLO, MediaPipe, Alert)
    - Main loop xử lý frame
    - Scoring & Logic
    """
    def __init__(self):
        """Khởi tạo tất cả components"""
        # Load config
        self.cfg = DMSConfig()
        
        # Setup logger
        self.logger = DMSLogger.setup(self.cfg.LOG_DIR)
        
        # Khởi tạo các module
        self.alert_system = AlertSystem(self.cfg.ALERT_SOUND_PATH, self.logger)
        self.object_detector = ObjectDetector(self.cfg, self.logger)
        
        # Camera & Face Analyzer (init sau khi mở camera)
        self.cap = None
        self.face_analyzer = None
        
        # === STATE VARIABLES ===
        self.alertness_meter = 0.0      # Điểm nguy hiểm (0-50)
        self.frame_count = 0            # Đếm frame
        self.fps_values = deque(maxlen=30)  # Lưu 30 FPS gần nhất
        self.running = True             # Flag để thoát loop

    def initialize_camera(self):
            """
            Mở camera và khởi tạo FaceAnalyzer
            Returns:
                bool: True nếu thành công
            """
            self.logger.info(f"Opening camera {self.cfg.CAMERA_ID}...")
            self.cap = cv2.VideoCapture(self.cfg.CAMERA_ID)
            
            if not self.cap.isOpened():
                self.logger.critical("Cannot open camera!")
                return False
            
            # Đọc 1 frame để lấy kích thước
            ret, frame = self.cap.read()
            if ret:
                h, w = frame.shape[:2]
                self.face_analyzer = FaceAnalyzer(w, h)
                self.logger.info(f"Camera initialized: {w}x{h}")
            
            return True

    def run(self):
        """
        Main loop chính
        - Đọc frame từ camera
        - YOLO detection (skip frames)
        - MediaPipe face analysis
        - Logic & Scoring
        - Trigger alarm
        - Draw UI
        """
        # Mở camera
        if not self.initialize_camera():
            return

        self.logger.info("System Started. Press 'q' to exit.")
        prev_time = time.time()
        
        # === CACHE VARIABLES ===
        # Lưu kết quả YOLO để dùng lại khi skip frames
        cached_yolo_plot = None     # Frame đã vẽ YOLO boxes
        cached_dangers = []         # Danh sách class nguy hiểm
        cached_seatbelt = False     # Có dây an toàn không

        while self.running:
            try:
                # --- ĐỌC FRAME ---
                ret, frame = self.cap.read()
                if not ret:
                    self.logger.warning("Frame not read. Skipping...")
                    time.sleep(0.1)
                    continue

                # --- TÍNH FPS ---
                current_time = time.time()
                delta = current_time - prev_time
                prev_time = current_time

                if delta > 0:
                    self.fps_values.append(1.0 / delta)
                # --- CHUẨN BỊ FRAME ---
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                annotated_frame = frame.copy()

                # ========================================
                # 1. YOLO PROCESSING (Skip frames để tăng FPS)
                # ========================================
                if self.frame_count % self.cfg.YOLO_SKIP_FRAMES == 0:
                    # Chạy YOLO detection
                    detections, raw_results = self.object_detector.detect(frame)

                    # Lọc ra các class nguy hiểm
                    cached_dangers = [d[0] for d in detections if d[0] in self.cfg.DANGEROUS_CLASSES]
                    
                    cached_seatbelt = any(d[0] == 'seat belt' for d in detections)

                    # VẼ CHỈ NHỮNG BOXES THỎA MÃN NGƯỠNG
                    if raw_results and len(detections) > 0:
                        # Tạo list indices của boxes thỏa mãn threshold
                        keep_indices = []
                        for i, box in enumerate(raw_results.boxes.data.tolist()):
                            _, _, _, _, score, class_id = box
                            class_name = raw_results.names[int(class_id)].lower()
                            thresh = self.cfg.CONF_THRESHOLDS.get(class_name, 0.5)
                            
                            # Chỉ giữ box nếu score >= threshold
                            if score >= thresh:
                                keep_indices.append(i)
                        
                        # Lọc boxes theo indices
                        if keep_indices:
                            raw_results.boxes = raw_results.boxes[keep_indices]
                            cached_yolo_plot = raw_results.plot(img=frame)
                        else:
                            # Không có box nào thỏa mãn → không vẽ gì
                            cached_yolo_plot = frame
                    else:
                        cached_yolo_plot = frame
                        
                # Dùng cached visualization
                if cached_yolo_plot is not None:
                    annotated_frame = cached_yolo_plot

                # ========================================
                # 2. FACE PROCESSING (MediaPipe)
                # ========================================
                face_data = self.face_analyzer.process(rgb_frame)
                
                # ========================================
                # 3. LOGIC & SCORING
                # ========================================
                is_dangerous = False
                
                # Kiểm tra YOLO dangers
                if cached_dangers:
                    is_dangerous = True
                    # Uncomment để log chi tiết:
                    # self.logger.info(f"YOLO Warning: {cached_dangers}")

                # Kiểm tra Face dangers
                if face_data["landmarks_detected"]:
                    # Quay đầu
                    if face_data["direction"] != "Front":
                        is_dangerous = True
                    
                    # Mắt nhắm
                    if face_data["ear"] < self.cfg.EAR_THRESHOLD:
                        is_dangerous = True
                
                # Tính điểm Alertness
                if is_dangerous:
                    # Tăng điểm khi nguy hiểm
                    self.alertness_meter += self.cfg.CHARGE_RATE * delta
                else:
                    # Giảm điểm khi an toàn
                    self.alertness_meter -= self.cfg.DECAY_RATE * delta
                
                # Giới hạn điểm trong khoảng [0, THRESHOLD]
                self.alertness_meter = max(0.0, min(
                    self.alertness_meter, 
                    self.cfg.ALERTNESS_THRESHOLD
                ))

# ========================================
# 4. ALERTING
# ========================================
                if self.alertness_meter >= self.cfg.ALERTNESS_THRESHOLD:
                    # Trigger alarm
                    self.alert_system.trigger_alarm()
                    
                    # Vẽ viền đỏ cảnh báo
                    h, w = annotated_frame.shape[:2]
                    cv2.rectangle(annotated_frame, (0,0), (w, h), (0,0,255), 5)
                    
                    # Text "DRIVER ALERT"
                    warning_text = "DRIVER ALERT"
                    text_size = cv2.getTextSize(warning_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
                    text_x = (w - text_size[0]) // 2
                    text_y = 50
                    
                    cv2.putText(
                        annotated_frame, warning_text, 
                        (text_x, text_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        1, (0,0,255), 2
                    )
# ========================================
# 5. UI DRAWING
# ========================================
                self._draw_ui(annotated_frame, face_data, cached_seatbelt, delta)

                # Hiển thị frame
                cv2.imshow("DMS Commercial V7", annotated_frame)
                
                # Tăng frame count
                self.frame_count += 1
                
                # Nhấn 'q' để thoát
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.running = False

            except Exception as e:
                # Bắt lỗi để tránh crash app
                self.logger.error(f"Critical Loop Error: {e}")
                time.sleep(1)  # Chờ 1s trước khi retry

        # Cleanup khi thoát
        self.cleanup()

    def _draw_ui(self, img, face_data, seatbelt, delta):
        """
        Vẽ giao diện người dùng - GIỐNG Y HỆT Application_v6
        """
        h, w = img.shape[:2]
        
        # --- HELPER FUNCTION: Vẽ text với bóng đổ ---
        def draw_info_text(text, x, y, color=(255, 255, 255), size=0.5):
            # Bóng đổ
            cv2.putText(img, text, (x+1, y+1), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 1, cv2.LINE_AA)
            # Text chính
            cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
        
        # --- THÔNG TIN GÓC TRÊN TRÁI ---
        y_pos = 20
        
        # Head direction với màu động
        head_color = (0, 255, 0) if face_data['direction'] == "Front" else (0, 0, 255)
        draw_info_text(f"Head: {face_data['direction']}", 10, y_pos, head_color)
        y_pos += 20
        
        # Eyes với màu động
        if face_data['landmarks_detected']:
            eye_color = (0, 255, 0) if face_data['ear'] >= self.cfg.EAR_THRESHOLD else (0, 0, 255)
            draw_info_text(f"Eyes: {face_data['ear']:.2f}", 10, y_pos, eye_color)
            y_pos += 20
        
        # Belt với màu động
        belt_color = (0, 255, 0) if seatbelt else (0, 165, 255)
        draw_info_text(f"Belt: {'OK' if seatbelt else 'NO'}", 10, y_pos, belt_color)
        
        # --- THANH ĐIỂM SỐ - DƯỚI CÙNG, GIỮA MÀN HÌNH ---
        bar_w = 300
        bar_h = 8
        bar_x = (w - bar_w) // 2
        bar_y = h - 30
        
        fill_w = int((self.alertness_meter / self.cfg.ALERTNESS_THRESHOLD) * bar_w)
        
        # Background thanh
        cv2.rectangle(img, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (80, 80, 80), -1)
        
        # Màu thanh theo mức độ
        if self.alertness_meter / self.cfg.ALERTNESS_THRESHOLD < 0.5:
            bar_color = (0, 255, 0)      # Xanh lá
        elif self.alertness_meter / self.cfg.ALERTNESS_THRESHOLD < 0.8:
            bar_color = (0, 255, 255)    # Vàng
        else:
            bar_color = (0, 0, 255)      # Đỏ
        
        if fill_w > 0:
            cv2.rectangle(img, (bar_x, bar_y), (bar_x+fill_w, bar_y+bar_h), bar_color, -1)
        
        # Text điểm nhỏ
        score_text = f"Alert: {int(self.alertness_meter)}"
        draw_info_text(score_text, bar_x, bar_y-5, (255, 255, 255), 0.4)
        
        # --- FPS GÓC DƯỚI PHẢI ---
        avg_fps = sum(self.fps_values)/len(self.fps_values) if self.fps_values else 0
        draw_info_text(f"FPS:{avg_fps:.0f}", w-70, h-10, (150, 150, 150), 0.5)

    def cleanup(self):
        """
        Dọn dẹp tài nguyên khi thoát
        - Release camera
        - Đóng windows
        - Tắt pygame
        """
        self.logger.info("Shutting down system...")
        
        if self.cap: 
            self.cap.release()
        
        cv2.destroyAllWindows()
        
        try: 
            pygame.mixer.quit()
        except: 
            pass
        
        self.logger.info("System shutdown complete.")


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    """
    Điểm khởi động chương trình
    - Tạo DriverMonitorApp instance
    - Chạy main loop
    """
    app = DriverMonitorApp()
    app.run()
                    

              
