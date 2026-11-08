"""
patch_geoclip.py - Fix incompatibility between geoclip and newer transformers
"""
import geoclip
import os

# Find the file to patch
geoclip_dir = os.path.dirname(geoclip.__file__)
file_path = os.path.join(geoclip_dir, 'model', 'image_encoder.py')

print(f"Patching: {file_path}")

# Read
with open(file_path, 'r') as f:
    content = f.read()

# Show original
print("\n--- BEFORE ---")
print(content)

# Fix: unwrap the output
old_line = "x = self.CLIP.get_image_features(pixel_values=x)"
new_line = """out = self.CLIP.get_image_features(pixel_values=x)
        # Handle both older (tensor) and newer (wrapped) transformers versions
        x = out.image_embeds if hasattr(out, 'image_embeds') else (out.pooler_output if hasattr(out, 'pooler_output') else out)"""

if old_line in content:
    content = content.replace(old_line, new_line)
    with open(file_path, 'w') as f:
        f.write(content)
    print("\n✅ PATCHED SUCCESSFULLY!")
else:
    print("\n⚠️ Original line not found - file may already be patched or have different content")
    print("\n--- CURRENT ---")
    print(content)