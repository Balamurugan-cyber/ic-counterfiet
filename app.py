from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = Flask(__name__)
CORS(app)

MODEL_PATH = r"C:\Users\balam\Downloads\casia_detector.h5"
model = tf.keras.models.load_model(MODEL_PATH)
class_names = ["fake", "genuine"] # Adjust if needed

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    file = request.files['image']
    img = Image.open(file.stream).resize((128, 128))
    img_array = np.array(img) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_batch)
    print(f"Raw prediction output: {prediction}")  # Debug print
    predicted_class = class_names[np.argmax(prediction)]
    confidence = float(np.max(prediction)) * 100
    return jsonify({
        'predicted_class': predicted_class,
        'confidence': confidence,
        'raw_prediction': prediction.tolist()
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
