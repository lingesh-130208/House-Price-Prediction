"""Exploratory data analysis and plots."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from src.data import FEATURE_COLUMNS,TARGET_COLUMN,load_housing_data
from src.paths import ARTIFACTS_DIR
def main() -> None:
    frame=load_housing_data(); output=ARTIFACTS_DIR/"eda"; output.mkdir(parents=True,exist_ok=True)
    print("Dataset shape:",frame.shape); print("\nData types:\n",frame.dtypes); print("\nMissing values:\n",frame.isna().sum()); print("\nSummary statistics:\n",frame.describe().round(3).to_string())
    corr=frame.corr(numeric_only=True); print("\nCorrelation with target:\n",corr[TARGET_COLUMN].drop(TARGET_COLUMN).sort_values(ascending=False).to_string())
    plt.figure(figsize=(10,8)); sns.heatmap(corr,cmap="coolwarm",center=0,annot=True,fmt=".2f"); plt.title("California Housing Feature Correlations"); plt.tight_layout(); plt.savefig(output/"correlation_heatmap.png",dpi=150); plt.close()
    frame[FEATURE_COLUMNS].hist(figsize=(14,10),bins=30); plt.suptitle("Feature Distributions"); plt.tight_layout(); plt.savefig(output/"feature_distributions.png",dpi=150); plt.close(); print(f"\nEDA plots saved in {output}")
if __name__=="__main__": main()
