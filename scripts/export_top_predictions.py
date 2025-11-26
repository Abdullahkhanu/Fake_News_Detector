import pandas as pd

# Load the predictions with confidence
df = pd.read_csv("val_predictions_with_confidence.csv")

# Separate into real and fake
real_df = df[df["predicted_label"] == "real"].sort_values(by="confidence", ascending=False).head(10)
fake_df = df[df["predicted_label"] == "fake"].sort_values(by="confidence", ascending=False).head(10)

# Save them to separate CSVs
real_df.to_csv("top_real_predictions.csv", index=False)
fake_df.to_csv("top_fake_predictions.csv", index=False)

print("✅ Exported top confident real & fake predictions to:")
print("→ top_real_predictions.csv")
print("→ top_fake_predictions.csv")
