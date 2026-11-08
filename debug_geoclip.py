import pandas as pd

sample = pd.read_csv('sample_submission.csv')
mine   = pd.read_csv('submission_geoclip.csv')

print(f"Sample: {len(sample)} rows, cols: {sample.columns.tolist()}")
print(f"Mine:   {len(mine)} rows, cols: {mine.columns.tolist()}")

sample_ids = set(sample['image_id'].astype(str))
mine_ids   = set(mine['image_id'].astype(str))

matching = sample_ids & mine_ids
print(f"\nMatching IDs: {len(matching)}/500")

if len(matching) == 500:
    print("✅ READY TO UPLOAD!")
else:
    print("❌ MISMATCH - do NOT upload")

print(f"\nFirst 5 predictions:")
print(mine.head())