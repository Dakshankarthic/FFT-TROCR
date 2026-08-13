import pandas as pd

df = pd.read_csv('trocr_data/labels.csv')
df = df.dropna(subset=['text'])
df['text'] = df['text'].astype(str)
df = df[df['text'].str.strip() != '']
print(f"Total labeled English samples: {len(df)}")

hindi_chars = 0
for t in df['text']:
    if any(0x0900 <= ord(c) <= 0x097F for c in str(t)):
        hindi_chars += 1
print(f"Samples with Hindi chars: {hindi_chars}")
print(f"English-only samples: {len(df) - hindi_chars}")

# Show unique form image sources
sources = set()
for fn in df['file_name']:
    base = fn.split('_crop_')[0] if '_crop_' in fn else fn
    sources.add(base)
print(f"\nTotal unique form images: {len(sources)}")
print(f"\nSample labels (first 15):")
for i, row in df.head(15).iterrows():
    print(f"  {row['text']}")
print(f"\nSample labels (last 10):")
for i, row in df.tail(10).iterrows():
    print(f"  {row['text']}")
