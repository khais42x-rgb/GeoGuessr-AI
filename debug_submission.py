"""
debug_submission.py - Find why Kaggle rejected the submission
"""
import pandas as pd

# Load both files
sample = pd.read_csv('sample_submission.csv')
mine   = pd.read_csv('submission.csv')

print("=" * 60)
print("SAMPLE SUBMISSION (what Kaggle expects)")
print("=" * 60)
print(f"Rows: {len(sample)}")
print(f"Columns: {sample.columns.tolist()}")
print(f"First 3 image_ids:")
for i in range(3):
    print(f"  [{sample['image_id'].iloc[i]}]  length={len(str(sample['image_id'].iloc[i]))}")

print()
print("=" * 60)
print("YOUR SUBMISSION")
print("=" * 60)
print(f"Rows: {len(mine)}")
print(f"Columns: {mine.columns.tolist()}")
print(f"First 3 image_ids:")
for i in range(3):
    print(f"  [{mine['image_id'].iloc[i]}]  length={len(str(mine['image_id'].iloc[i]))}")

print()
print("=" * 60)
print("MATCHING CHECK")
print("=" * 60)

sample_ids = set(sample['image_id'].astype(str))
mine_ids   = set(mine['image_id'].astype(str))

in_sample_not_mine = sample_ids - mine_ids
in_mine_not_sample = mine_ids - sample_ids
matching           = sample_ids & mine_ids

print(f"Matching IDs:              {len(matching)}")
print(f"Missing from your file:    {len(in_sample_not_mine)}")
print(f"Extra in your file:        {len(in_mine_not_sample)}")

if in_sample_not_mine:
    print(f"\nExamples missing from yours:")
    for x in list(in_sample_not_mine)[:5]:
        print(f"  [{x}]")

if in_mine_not_sample:
    print(f"\nExamples extra in yours:")
    for x in list(in_mine_not_sample)[:5]:
        print(f"  [{x}]")