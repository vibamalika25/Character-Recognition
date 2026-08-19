import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ============================================
# 1. LOAD AND EXPLORE THE DATASET
# ============================================
print("="*60)
print("🔤 CHARACTER RECOGNITION USING SVM")
print("="*60)

print("Loading MNIST dataset...")
# Fetch MNIST dataset (contains 70,000 images of handwritten digits)
# X will be (70000, 784), each row is a flattened 28x28 image
# y will be (70000, ) labels for digits 0-9
X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False, parser='pandas')

print(f"✅ Dataset loaded successfully!")
print(f"   Shape: {X.shape[0]} samples, {X.shape[1]} features")

# Display some sample images
fig, axes = plt.subplots(2, 5, figsize=(10, 5))
for i, ax in enumerate(axes.ravel()):
    # Reshape the 784-pixel vector to 28x28 for display
    ax.imshow(X[i].reshape(28, 28), cmap='gray')
    ax.set_title(f"Label: {int(y[i])}")
    ax.axis('off')
plt.tight_layout()
plt.show()

# ============================================
# 2. DATA PREPROCESSING
# ============================================
print("\n" + "="*60)
print("🔧 DATA PREPROCESSING")
print("="*60)

# Splitting the dataset into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"✅ Training set: {len(y_train)} samples")
print(f"✅ Testing set: {len(y_test)} samples")

# Convert labels to integers
y_train = y_train.astype(int)
y_test = y_test.astype(int)

# Normalize pixel values to range [0, 1] for better SVM performance
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✅ Features normalized (StandardScaler)")

# ============================================
# 3. TRAIN SVM CLASSIFIER
# ============================================
print("\n" + "="*60)
print("🚀 TRAINING SVM CLASSIFIER")
print("="*60)

# Create an SVM with RBF kernel.
# RBF is a good default for image classification tasks.
print("Training SVM with RBF kernel...")
svm_model = svm.SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
svm_model.fit(X_train_scaled, y_train)
print("✅ SVM training complete!")

# ============================================
# 4. EVALUATE THE MODEL
# ============================================
print("\n" + "="*60)
print("📊 MODEL EVALUATION")
print("="*60)

# Make predictions on the test set
y_pred = svm_model.predict(X_test_scaled)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"📈 Test Set Accuracy: {accuracy:.4f}")

# Detailed classification report
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()
tick_marks = np.arange(10)
plt.xticks(tick_marks, range(10))
plt.yticks(tick_marks, range(10))
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.show()

# ============================================
# 5. PREDICT NEW IMAGES (Function)
# ============================================
def predict_character(image_data):
    """
    Predicts a character from a 28x28 grayscale image data (array or flattened vector).
    """
    # Ensure input is a numpy array and flatten if necessary
    if isinstance(image_data, np.ndarray):
        if image_data.ndim == 2:
            image_data = image_data.reshape(1, -1)
        elif image_data.ndim == 1:
            image_data = image_data.reshape(1, -1)
    else:
        raise ValueError("Input must be a numpy array.")

    # Preprocess using the same scaler used on the training data
    image_scaled = scaler.transform(image_data)
    prediction = svm_model.predict(image_scaled)
    return int(prediction[0])

# Test the prediction function on a few test samples
print("\n" + "="*60)
print("🎯 PREDICTIONS ON SAMPLE TEST IMAGES")
print("="*60)
sample_indices = np.random.choice(len(X_test), 5, replace=False)
plt.figure(figsize=(10, 3))
for i, idx in enumerate(sample_indices):
    actual_label = y_test[idx]
    predicted_label = predict_character(X_test[idx])
    plt.subplot(1, 5, i+1)
    plt.imshow(X_test[idx].reshape(28, 28), cmap='gray')
    plt.title(f'Pred: {predicted_label}\nActual: {actual_label}')
    plt.axis('off')
plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("✅ CHARACTER RECOGNITION COMPLETE")
print("="*60)
