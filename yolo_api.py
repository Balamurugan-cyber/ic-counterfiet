from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image
import io
import numpy as np
import traceback
from ic_detector import ICDetector
from utils.logging_config import logger
import os
from datetime import datetime

app = Flask(__name__)
# Enable CORS with additional options
CORS(app, resources={
    r"/*": {
        "origins": ["http://localhost:3000"],
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"],
    }
})

# Initialize models
try:
    logger.info("Initializing models...")
    
    # Check if YOLO model exists
    yolo_path = 'yolov8n.pt'
    if not os.path.exists(yolo_path):
        logger.error(f"YOLO model not found at {yolo_path}")
        raise FileNotFoundError(f"YOLO model not found at {yolo_path}")
    
    # Initialize YOLO model
    logger.info("Loading YOLO model...")
    yolo_model = YOLO(yolo_path)
    logger.info("YOLO model loaded successfully")
    
    # Initialize IC detector
    logger.info("Loading IC detector...")
    ic_detector = ICDetector()
    logger.info("IC detector loaded successfully")
    
except Exception as e:
    error_msg = f"Error loading models: {str(e)}"
    logger.error(f"{error_msg}\n{traceback.format_exc()}")
    raise

@app.route('/detect', methods=['POST'])
def detect():
    try:
        # Check if image was uploaded
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        
        file = request.files['image']
        
        # Validate file type
        if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            return jsonify({'error': 'Invalid file type. Please upload an image.'}), 400
        
        # Read and process image
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))
        
        # Run YOLO detection
        results = yolo_model(img)
        
        # Process results
        detections = []
        for r in results:
            for box in r.boxes:
                detection = {
                    'class': int(box.cls),
                    'confidence': float(box.conf),
                    'bbox': [float(x) for x in box.xyxy[0].tolist()]
                }
                detections.append(detection)
        
        return jsonify({
            'success': True,
            'detections': detections,
            'message': f'Found {len(detections)} objects'
        })
    
    except Exception as e:
        error_msg = f"Error in detection: {str(e)}"
        logger.error(f"{error_msg}\n{traceback.format_exc()}")
        return jsonify({
            'success': False,
            'error': error_msg,
            'message': 'An error occurred during detection. Check server logs for details.'
        }), 500

@app.route('/detect_ic', methods=['POST'])
def detect_ic():
    try:
        # Check if image was uploaded
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        
        file = request.files['image']
        
        # Validate file type
        if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            return jsonify({'error': 'Invalid file type. Please upload an image.'}), 400
        
        # Read and process image
        img = Image.open(file.stream)
        
        # Run IC detection
        result = ic_detector.predict(img)
        
        return jsonify({
            'success': True,
            'prediction': result['prediction'],
            'confidence': result['confidence'],
            'class_probabilities': result['class_probabilities']
        })
    
    except Exception as e:
        error_msg = f"Error in IC detection: {str(e)}"
        logger.error(f"{error_msg}\n{traceback.format_exc()}")
        return jsonify({
            'success': False,
            'error': error_msg,
            'message': 'An error occurred during IC detection. Check server logs for details.'
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    try:
        yolo_status = "loaded" if yolo_model is not None else "not loaded"
        ic_status = "loaded" if ic_detector is not None else "not loaded"
        
        return jsonify({
            'status': 'healthy',
            'yolo_model': {
                'status': yolo_status,
                'path': 'yolov8n.pt'
            },
            'ic_detector': {
                'status': ic_status,
                'path': os.path.join('models', 'casia_detector.h5')
            },
            'server_time': datetime.now().isoformat()
        })
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}\n{traceback.format_exc()}")
        return jsonify({
            'status': 'unhealthy',
            'error': str(e)
        }), 500
def health_check():
    return jsonify({
        'status': 'healthy',
        'yolo_model_loaded': yolo_model is not None,
        'ic_detector_loaded': ic_detector.model is not None
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
