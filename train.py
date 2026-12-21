import yaml

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# 1. Load YAML configuration
with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

# 2. Load Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Initialize model using YAML hyperparameters
model = RandomForestClassifier(
    n_estimators=config["model"]["n_estimators"],
    max_depth=config["model"]["max_depth"],
    min_samples_split=config["model"]["min_samples_split"],
    random_state=42
)

# 5. Train model
model.fit(X_train, y_train)

# 6. Make predictions
y_pred = model.predict(X_test)

# 7. Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("Model Training Completed!")
print("-------------------------")
print("Hyperparameters:", config["model"])
print("Model Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
