import os

dirs = ['train', 'valid', 'test']
classes = ['normal', 'cataract', 'diabetic_retinopathy', 'glaucoma']

print("Image counts:")
print("=" * 50)
for d in dirs:
    print(f"\n{d.upper()}:")
    for c in classes:
        path = os.path.join(d, c)
        if os.path.exists(path):
            count = len([f for f in os.listdir(path) if f.endswith(('.jpg', '.jpeg', '.png'))])
            print(f"  {c}: {count}")
        else:
            print(f"  {c}: directory not found")
