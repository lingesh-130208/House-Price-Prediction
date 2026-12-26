"""Train and evaluate the Linear Regression model."""
from src.data import load_housing_data
from src.model import save_metrics,save_model,train_and_evaluate
from src.paths import METRICS_PATH,MODEL_PATH
def main() -> None:
    print("Loading California Housing dataset..."); data=load_housing_data(); print(f"Loaded {len(data):,} rows and {len(data.columns)-1} features.")
    model,metrics=train_and_evaluate(data); save_model(model,MODEL_PATH); save_metrics(metrics,METRICS_PATH)
    print("\nEvaluation on held-out test data")
    for metric in ("mae","mse","rmse","r2"): print(f"{metric.upper():>5}: {metrics[metric]:.4f}")
    print(f"\nModel saved to: {MODEL_PATH}\nMetrics saved to: {METRICS_PATH}")
if __name__=="__main__": main()
