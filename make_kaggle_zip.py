import zipfile, os

z = zipfile.ZipFile('kaggle_upload.zip', 'w', zipfile.ZIP_DEFLATED)
z.write('train_trocr_hindi.py')
z.write('trocr_data/labels.csv', 'trocr_data/labels.csv')

crops = os.listdir('trocr_data/crops')
for f in crops:
    if f.lower().endswith('.jpg'):
        z.write(os.path.join('trocr_data/crops', f), os.path.join('trocr_data/crops', f))

z.close()
size_mb = round(os.path.getsize('kaggle_upload.zip') / 1024 / 1024, 1)
print(f'Done! kaggle_upload.zip created — {size_mb} MB, {len(crops)} crop images packed.')
