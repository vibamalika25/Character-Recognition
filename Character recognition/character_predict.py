"""
predict.py - Character Recognition using Trained SVM Model
Predicts digits from images using the trained SVM classifier
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.metrics import accuracy_score
import joblib
import os
import sys

print("="*60)
print("🔤 CHARACTER RECOGNITION PREDICTOR")
print("="*60)

# ============================================
# LOAD OR TRAIN MODEL
# ============================================

def train_model():
    """
    Train a new SVM model if no saved model exists.
    """
    print("\n📂 Training new SVM model...")
    
    # Load MNIST dataset
    print("   Loading MNIST dataset...")
    X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False, parser='pandas')
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_train = y_train.astype(int)
    y_test = y_test.astype(int)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train SVM
    print("   Training SVM with RBF kernel...")
    model = svm.SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"   ✅ Model trained! Accuracy: {accuracy:.4f}")
    
    # Save model and scaler
    joblib.dump(model, 'svm_character_model.pkl')
    joblib.dump(scaler, 'svm_scaler.pkl')
    print("   ✅ Model saved as 'svm_character_model.pkl'")
    print("   ✅ Scaler saved as 'svm_scaler.pkl'")
    
    return model, scaler

def load_model():
    """
    Load the trained SVM model and scaler from files.
    """
    model_path = 'svm_character_model.pkl'
    scaler_path = 'svm_scaler.pkl'
    
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        try:
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            print("✅ Model and scaler loaded successfully!")
            return model, scaler
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return train_model()
    else:
        print("⚠️ Model files not found. Training new model...")
        return train_model()

# ============================================
# PREDICTION FUNCTIONS
# ============================================

def predict_character(image_data, model, scaler):
    """
    Predict a character from a 28x28 grayscale image.
    
    Parameters:
    -----------
    image_data : numpy array
        Can be:
        - 28x28 array (2D)
        - 784-element array (1D, flattened)
        - 1x784 array (2D)
    
    Returns:
    --------
    int: Predicted digit (0-9)
    """
    try:
        # Convert to numpy array if needed
        if not isinstance(image_data, np.ndarray):
            image_data = np.array(image_data)
        
        # Ensure correct shape
        if image_data.ndim == 2:
            if image_data.shape == (28, 28):
                image_data = image_data.reshape(1, -1)
            else:
                image_data = image_data.reshape(1, -1)
        elif image_data.ndim == 1:
            image_data = image_data.reshape(1, -1)
        elif image_data.ndim == 3:
            # For batch prediction (multiple images)
            image_data = image_data.reshape(image_data.shape[0], -1)
        
        # Scale the input using the same scaler
        image_scaled = scaler.transform(image_data)
        
        # Make prediction
        prediction = model.predict(image_scaled)
        
        return prediction
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return None

def predict_single_image(image_path, model, scaler):
    """
    Predict a character from an image file.
    Supports: PNG, JPG, BMP, etc.
    """
    try:
        from PIL import Image
        
        # Load image
        img = Image.open(image_path).convert('L')  # Convert to grayscale
        img = img.resize((28, 28))  # Resize to 28x28
        
        # Convert to numpy array
        img_array = np.array(img)
        
        # Invert if needed (MNIST is black on white background)
        # If your image is white on black, comment out the next line
        img_array = 255 - img_array  # Invert colors
        
        # Normalize to [0, 1]
        img_array = img_array / 255.0
        
        # Display the image
        plt.figure(figsize=(4, 4))
        plt.imshow(img_array, cmap='gray')
        plt.title('Input Image')
        plt.axis('off')
        plt.show()
        
        # Predict
        predictions = predict_character(img_array, model, scaler)
        
        if predictions is not None:
            predicted_digit = int(predictions[0])
            print(f"✅ Predicted Digit: {predicted_digit}")
            return predicted_digit
        else:
            return None
            
    except Exception as e:
        print(f"❌ Error processing image: {e}")
        return None

def interactive_prediction(model, scaler):
    """
    Interactive mode - user draws a digit or enters image path.
    """
    print("\n" + "="*60)
    print("🎯 INTERACTIVE CHARACTER PREDICTION")
    print("="*60)
    print("\nOptions:")
    print("1. Predict from image file")
    print("2. Predict from numpy array (random sample)")
    print("3. Predict from MNIST test sample")
    print("4. Generate and predict random digit")
    print("5. Exit")
    
    choice = input("\nEnter your choice (1-5): ").strip()
    
    if choice == '1':
        image_path = input("📁 Enter image path: ").strip()
        if os.path.exists(image_path):
            predict_single_image(image_path, model, scaler)
        else:
            print(f"❌ File not found: {image_path}")
    
    elif choice == '2':
        # Get array input from user
        arr_input = input("Enter 784 numbers (comma-separated): ").strip()
        try:
            values = [float(x.strip()) for x in arr_input.split(',')]
            if len(values) == 784:
                img_array = np.array(values).reshape(1, -1)
                predictions = predict_character(img_array, model, scaler)
                if predictions is not None:
                    print(f"✅ Predicted Digit: {int(predictions[0])}")
            else:
                print(f"❌ Expected 784 values, got {len(values)}")
        except:
            print("❌ Invalid input format")
    
    elif choice == '3':
        # Load a random test sample from MNIST
        X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False, parser='pandas')
        idx = np.random.randint(0, len(X))
        sample = X[idx]
        actual = int(y[idx])
        
        print(f"📊 Test Sample {idx}: Actual Label = {actual}")
        plt.figure(figsize=(4, 4))
        plt.imshow(sample.reshape(28, 28), cmap='gray')
        plt.title(f'Test Sample (Actual: {actual})')
        plt.axis('off')
        plt.show()
        
        predictions = predict_character(sample, model, scaler)
        if predictions is not None:
            predicted = int(predictions[0])
            print(f"✅ Predicted Digit: {predicted}")
            print(f"   {'✅ Correct!' if predicted == actual else '❌ Incorrect'}")
    
    elif choice == '4':
        # Generate a synthetic digit
        generate_random_digit(model, scaler)
    
    elif choice == '5':
        print("👋 Goodbye!")
    
    else:
        print("❌ Invalid choice")

def generate_random_digit(model, scaler):
    """
    Generate a random digit-like pattern for testing.
    """
    # Create a random 28x28 image
    digit = np.zeros((28, 28))
    
    # Add some random blobs to simulate a digit
    from scipy.ndimage import gaussian_filter
    
    for _ in range(np.random.randint(1, 4)):
        x = np.random.randint(5, 23)
        y = np.random.randint(5, 23)
        size = np.random.randint(3, 8)
        digit[x:x+size, y:y+size] = np.random.randint(80, 255)
    
    # Apply Gaussian blur for smoothness
    digit = gaussian_filter(digit, sigma=1)
    digit = np.clip(digit, 0, 255)
    digit = digit / 255.0
    
    # Display the generated digit
    plt.figure(figsize=(4, 4))
    plt.imshow(digit, cmap='gray')
    plt.title('Generated Digit')
    plt.axis('off')
    plt.show()
    
    # Predict
    predictions = predict_character(digit, model, scaler)
    if predictions is not None:
        print(f"✅ Predicted Digit: {int(predictions[0])}")

def batch_prediction(model, scaler, n_samples=5):
    """
    Predict multiple random samples from MNIST test set.
    """
    X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False, parser='pandas')
    
    # Get random samples
    indices = np.random.choice(len(X), n_samples, replace=False)
    
    fig, axes = plt.subplots(1, n_samples, figsize=(n_samples * 2, 2))
    if n_samples == 1:
        axes = [axes]
    
    correct = 0
    for i, idx in enumerate(indices):
        sample = X[idx]
        actual = int(y[idx])
        
        predictions = predict_character(sample, model, scaler)
        if predictions is not None:
            predicted = int(predictions[0])
            is_correct = predicted == actual
            correct += is_correct
            
            # Display
            axes[i].imshow(sample.reshape(28, 28), cmap='gray')
            axes[i].set_title(f'Pred: {predicted}\nActual: {actual}')
            axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"\n📊 Batch Prediction Results:")
    print(f"   Correct: {correct}/{n_samples} ({correct/n_samples*100:.1f}%)")

# ============================================
# MAIN APPLICATION
# ============================================

def main():
    """
    Main application entry point.
    """
    # Load or train model
    model, scaler = load_model()
    
    if model is None or scaler is None:
        print("❌ Could not load or train model.")
        return
    
    print("\n📋 SELECT MODE:")
    print("1. Interactive Prediction")
    print("2. Batch Prediction (test multiple samples)")
    print("3. Test model accuracy on sample")
    print("4. Exit")
    
    choice = input("\nEnter your choice (1-4): ").strip()
    
    if choice == '1':
        interactive_prediction(model, scaler)
    
    elif choice == '2':
        n = input("Number of samples (default: 5): ").strip()
        n = int(n) if n.isdigit() else 5
        batch_prediction(model, scaler, n)
    
    elif choice == '3':
        # Test on random samples and show accuracy
        X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False, parser='pandas')
        indices = np.random.choice(len(X), 20, replace=False)
        
        predictions = []
        actuals = []
        for idx in indices:
            predictions.append(int(model.predict(scaler.transform([X[idx]]))[0]))
            actuals.append(int(y[idx]))
        
        accuracy = sum(p == a for p, a in zip(predictions, actuals)) / len(indices)
        print(f"\n📊 Accuracy on {len(indices)} random samples: {accuracy:.4f}")
        
        # Show results
        fig, axes = plt.subplots(4, 5, figsize=(10, 8))
        for i, ax in enumerate(axes.ravel()):
            if i < len(indices):
                idx = indices[i]
                ax.imshow(X[idx].reshape(28, 28), cmap='gray')
                color = 'green' if predictions[i] == actuals[i] else 'red'
                ax.set_title(f'P:{predictions[i]} A:{actuals[i]}', color=color)
                ax.axis('off')
        plt.tight_layout()
        plt.show()
    
    elif choice == '4':
        print("👋 Goodbye!")
    
    else:
        print("❌ Invalid choice")

# ============================================
# SCRIPT ENTRY POINT
# ============================================

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 Interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
