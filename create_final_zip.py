import os
import zipfile

# Files required for final evaluation
required_files = [
    'report_ke_bros.pdf',
    'solution.ipynb',
    'submit_test_set_2.py',
    'models/adapter_combined.pth',
    'models/country_classifier_v2.pth',
    'submission_country_prior_v2_w0.7.csv'
]

print("🔍 Checking submission files...")
missing = []

for f in required_files:
    if os.path.exists(f):
        size_mb = os.path.getsize(f) / (1024 * 1024)
        print(f"  ✓ {f} ({size_mb:.2f} MB)")
    else:
        print(f"  ❌ MISSING: {f}")
        missing.append(f)

if missing:
    print(f"\n⚠️ Missing {len(missing)} required file(s)!")
    print("Please make sure 'report_ke_bros.pdf' is saved in this folder before zipping.")
else:
    zip_name = "ke_bros_submission.zip"
    with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for f in required_files:
            zipf.write(f, arcname=f)
            
    final_mb = os.path.getsize(zip_name) / (1024 * 1024)
    print(f"\n🎉 SUCCESS! Created '{zip_name}' ({final_mb:.2f} MB)")
    print("Upload 'ke_bros_submission.zip' to the Google Form now!")