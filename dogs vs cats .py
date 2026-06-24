
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Dataset Path
DATADIR = "train"
CATEGORIES = ["Cat", "Dog"]

data = []
labels = []

IMG_SIZE = 64

print("Loading Images...")

for category in CATEGORIES:

    path = os.path.join(DATADIR, category)
    label = CATEGORIES.index(category)

    count = 0

    for img in os.listdir(path):

        if count >= 500:
            break

        try:
            img_path = os.path.join(path, img)

            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

            data.append(image.flatten())
            labels.append(label)

            count += 1

        except Exception as e:
            print(e)

print("Images Loaded Successfully")

X = np.array(data)
y = np.array(labels)

print("Dataset Shape:", X.shape)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
print("Training SVM Model...")

model = SVC(kernel="linear")

model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Test Sample
sample = X_test[0]

prediction = model.predict([sample])

result = "Cat" if prediction[0] == 0 else "Dog"

print("\nPredicted Animal:", result)

# Show Image
image = sample.reshape(64, 64)

plt.imshow(image, cmap="gray")
plt.title("Prediction: " + result)
plt.axis("off")
plt.show()