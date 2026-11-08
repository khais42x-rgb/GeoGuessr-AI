"""
check.py - Shows your training history
"""
import json
import os

# Make sure the file exists first
if not os.path.exists('models/history.json'):
    print("❌ history.json not found!")
    print("   Files in models folder:")
    if os.path.exists('models'):
        for f in os.listdir('models'):
            print(f"   - {f}")
    else:
        print("   models folder doesn't exist")
    exit()

# Load the history
with open('models/history.json') as f:
    history = json.load(f)

print("=" * 60)
print("TRAINING HISTORY")
print("=" * 60)
print("Epoch | Train Loss | Val Loss | Median KM | Within 750km")
print("-" * 60)

for h in history:
    epoch  = h['epoch']
    train  = h['train_loss']
    val    = h['loss']
    median = h['median_km']
    w750   = h.get('within_750km', 0)

    print(f"  {epoch:2d}  |"
          f"   {train:.4f}   |"
          f"  {val:.4f}  |"
          f"  {median:6.0f}   |"
          f"   {w750:5.1f}%")

print("-" * 60)

# Analysis
first_loss = history[0]['train_loss']
last_loss  = history[-1]['train_loss']
best       = min(h['median_km'] for h in history)

print(f"\nANALYSIS:")
print(f"  First train loss: {first_loss:.4f}")
print(f"  Last train loss:  {last_loss:.4f}")
print(f"  Best median:      {best:.0f} km")

if last_loss < first_loss * 0.8:
    print(f"  Status: LEARNING WELL - loss dropped significantly")
elif last_loss < first_loss:
    print(f"  Status: LEARNING SLOWLY - loss dropped a little")
else:
    print(f"  Status: STUCK - loss did not improve")

print("=" * 60)