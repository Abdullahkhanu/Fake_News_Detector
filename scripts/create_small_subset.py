import pandas as pd

# Point to the files in their respective subfolders
train_df = pd.read_csv(r"C:\Users\Abdullah\Desktop\fakenewsproject\train\train_cleaned.csv")
val_df   = pd.read_csv(r"C:\Users\Abdullah\Desktop\fakenewsproject\val\val_cleaned.csv")

train_small = train_df.sample(3000, random_state=42)
val_small   = val_df.sample(1000, random_state=42)

train_small.to_csv(r"C:\Users\Abdullah\Desktop\fakenewsproject\train_small.csv", index=False)
val_small.to_csv(r"C:\Users\Abdullah\Desktop\fakenewsproject\val_small.csv", index=False)

print("Created train_small.csv & val_small.csv in the 'fakenewsproject' folder")
