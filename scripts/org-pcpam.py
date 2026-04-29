'''
Expected:
./datasets/PCPAm
    /images/...
    /data_description.xlsx
'''
import os
import shutil
import pandas as pd

grades = ['-', 'bd', 'md', 'pd']
cols = ['NAME', 'MAGNIFICATION', 'RESULT', 'HISTOLOGICAL GRADE']
root = os.path.dirname(os.path.dirname(__file__))
base = os.path.join(root, 'datasets', 'PCPAm')
images = os.path.join(base, 'images')

if not os.path.isdir(images): exit()

df = pd.read_excel(os.path.join(base, 'data_description.xlsx'), usecols=cols)
df = df.apply(lambda x: x.str.strip() if x.dtype == 'object' else x)
for name, mag, result, grade in df.itertuples(index=False):
    target_path = os.path.join(base, mag.lower(), result.lower())
    if result == 'CANCER' and grade != '-':
        target_path = os.path.join(target_path, grades[int(grade)])
    source_path = os.path.join(images, f'{name}.jpg')
    os.makedirs(target_path, exist_ok=True)
    if os.path.exists(source_path):
        shutil.move(source_path, target_path)

if os.path.isdir(images) and not os.listdir(images):
    shutil.rmtree(images)
