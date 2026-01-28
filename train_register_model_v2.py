import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


def main():
    # MLflow tracking URI points to host port 5500 (mapped from mlflow_server_v2:5000)
    mlflow.set_tracking_uri("http://localhost:5500")

    # Create or get experiment explicitly
    experiment_name = "rt_experiment_v2"
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(experiment_name)
    else:
        experiment_id = experiment.experiment_id

    # Simple binary classification data
    X, y = make_classification(
        n_samples=500,
        n_features=4,
        n_informative=2,
        n_redundant=0,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    with mlflow.start_run(
        run_name="RT_Churn_Prediction_Experiment_V2",
        experiment_id=experiment_id,
    ) as run:
        model = LogisticRegression()
        model.fit(X_train, y_train)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="rt_churn_model_v2",
            registered_model_name="rt_churn_prediction_model_v2",
            signature=mlflow.models.infer_signature(X_train, model.predict(X_train)),
        )

        acc = model.score(X_test, y_test)
        mlflow.log_metric("accuracy", acc)
        print(f"Model logged with run id: {run.info.run_id}, accuracy={acc}")

    client = mlflow.tracking.MlflowClient()
    client.transition_model_version_stage(
        name="rt_churn_prediction_model_v2",
        version=1,
        stage="Production",
    )
    print("Model rt_churn_prediction_model_v2 version 1 transitioned to Production.")


if __name__ == "__main__":
    main()
