import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import dagshub
dagshub.init(repo_owner='ahmedkhanzada299', repo_name='Experimenting-ML-Flow', mlflow=True)

mlflow.set_tracking_uri("https://dagshub.com/ahmedkhanzada299/Experimenting-ML-Flow.mlflow")

# Load Wine dataset
wine = load_wine()
X = wine.data
y = wine.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.10,
    random_state=42
)

# Model parameters
max_depth = 5
n_estimators = 8

# Mention your experiment below
mlflow.set_experiment("practice-Mlops")

with mlflow.start_run():

    # Create model
    rf = RandomForestClassifier(
        max_depth=max_depth,
        n_estimators=n_estimators,
        random_state=42
    )

    # Train model
    rf.fit(X_train, y_train)

    # Predictions
    y_pred = rf.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    # Log params and metrics
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_metric("accuracy", accuracy)

    # Log model
    mlflow.sklearn.log_model(rf, name="random_forest_model")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=wine.target_names,
        yticklabels=wine.target_names
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    # Save plot
    plt.savefig("confusion_matrix.png")
    plt.close()

    # Log artifacts
    mlflow.log_artifact("confusion_matrix.png")

    # Log current python file
    mlflow.log_artifact(__file__)

    # Set tags
    mlflow.set_tags({"Author": 'Ahmed', "Project": "Wine Classification"})


    print(f"Accuracy: {accuracy}")