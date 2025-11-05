import pandas as pd

df = pd.read_csv('fake_or_real_news.csv')

print('Sample REAL articles:')
for i in range(3):
    print(f'\n--- REAL {i+1} ---')
    print('Title:', df[df['label']=='REAL'].iloc[i]['title'])
    print('Text preview:', df[df['label']=='REAL'].iloc[i]['text'][:200])

print('\n\nSample FAKE articles:')
for i in range(3):
    print(f'\n--- FAKE {i+1} ---')
    print('Title:', df[df['label']=='FAKE'].iloc[i]['title'])
    print('Text preview:', df[df['label']=='FAKE'].iloc[i]['text'][:200])
