import pandas as pd

sample = pd.read_csv('sample_submission.csv')
mine   = pd.read_csv('submission_dinov2.csv')

print(f"Sample: {len(sample)} rows, columns: {sample.columns.tolist()}")
print(f"Mine:   {len(mine)} rows, columns: {mine.columns.tolist()}")

sample_ids = set(sample['image_id'].astype(str))
mine_ids   = set(mine['image_id'].astype(str))

matching = sample_ids & mine_ids
missing  = sample_ids - mine_ids
extra    = mine_ids - sample_ids

print(f"\nMatching IDs: {len(matching)}")
print(f"Missing:      {len(missing)}")
print(f"Extra:        {len(extra)}")

if len(matching) == 500 and len(missing) == 0 and len(extra) == 0:
    print("\n✅ READY TO UPLOAD!")
else:
    print("\n❌ FIX NEEDED")

print(f"\nSample predictions:")
print(mine.head())