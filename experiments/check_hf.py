import os

cache = os.path.expanduser('~/.cache/huggingface/hub')
if not os.path.exists(cache):
    print("No hub folder")
    exit()

items = []
for name in os.listdir(cache):
    path = os.path.join(cache, name)
    if os.path.isdir(path):
        size = sum(
            os.path.getsize(os.path.join(r, f))
            for r, d, files in os.walk(path)
            for f in files
        )
        items.append((size, name))

items.sort(reverse=True)
print(f"Total items: {len(items)}\n")
for size, name in items:
    print(f"  {size/1e9:>6.2f} GB  {name}")

total = sum(s for s, _ in items)
print(f"\nTotal: {total/1e9:.2f} GB")