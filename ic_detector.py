import tensorflow as tf
import numpy as np
from PIL import Image
import os
from utils.logging_config import logger

class ICDetector:
    def __init__(self):
        self.model_path = os.path.join(os.path.dirname(__file__), 'models', 'casia_detector.h5')
        self.model = None
        self.class_names = ["fake", "genuine"]
        self.input_size = (128, 128)
        self.load_model()

    def load_model(self):
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model file not found at {self.model_path}")
            
            self.model = tf.keras.models.load_model(self.model_path)
            logger.info("✅ IC Detection model loaded successfully!")
            
            # Log model summary
            self.model.summary(print_fn=logger.debug)
            
            # Verify model
            if self.verify_model():
                logger.info("✅ Model verification successful")
            
        except Exception as e:
            logger.error(f"🛑 Error loading model: {str(e)}")
            raise

    def predict(self, image):
        """
        Predict if an IC image is genuine or fake
        
        Args:
            image: PIL Image or path to image file
        
        Returns:
            dict: Contains prediction result and confidence score
        """
        try:
            # Handle both PIL Image and file path inputs
            if isinstance(image, str):
                image = Image.open(image)
            
            # Preprocess image
            img = image.resize(self.input_size)
            img_array = np.array(img) / 255.0
            img_batch = np.expand_dims(img_array, axis=0)

            # Make prediction
            prediction = self.model.predict(img_batch)
            predicted_class = self.class_names[np.argmax(prediction)]
            confidence = float(np.max(prediction) * 100)

            return {
                "prediction": predicted_class,
                "confidence": confidence,
                "class_probabilities": {
                    self.class_names[i]: float(prob * 100)
                    for i, prob in enumerate(prediction[0])
                }
            }

        except Exception as e:
            raise Exception(f"Error during prediction: {str(e)}")

    def verify_model(self):
        """Verify that the model is loaded and working correctly"""
        if self.model is None:
            return False
        
        try:
            # Create a small test image
            test_image = Image.new('RGB', self.input_size, color='white')
            _ = self.predict(test_image)
            return True
        except Exception as e:
            logger.error(f"Model verification failed: {e}")
            return False

# Example usage
if __name__ == "__main__":
    detector = ICDetector()
    test_image_path = r"path_to_test_image.jpg"
    try:
        result = detector.predict(test_image_path)
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.2f}%")
        print("Class probabilities:")
        for class_name, prob in result['class_probabilities'].items():
            print(f"  {class_name}: {prob:.2f}%")
    except Exception as e:
        print(f"Error: {e}")