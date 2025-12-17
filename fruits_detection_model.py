import numpy as np
import pandas as pd
import os

np.random.seed(42)

n_per_class = 20
apple = np.column_stack([np.random.normal(150, 8, n_per_class),
                         np.random.normal(0.8, .03, n_per_class),
                         np.random.normal(.6, .04, n_per_class)])

orange = np.column_stack([np.random.normal(130, 7, n_per_class),
                         np.random.normal(0.9, .02, n_per_class),
                         np.random.normal(.7, .03, n_per_class)])

banana = np.column_stack([np.random.normal(110, 6, n_per_class),
                         np.random.normal(0.65, .03, n_per_class),
                         np.random.normal(.88, .02, n_per_class)])

X = np.vstack([apple, orange, banana])
y = np.array(['apple'] * n_per_class + ['orange'] * n_per_class + ['banana'] * n_per_class)

df = pd.DataFrame(X, columns=['weight_g', 'color_score', 'texture_score'])
df['label'] = y


csv_path = 'toy_data.csv'
df.to_csv(csv_path, index=False)
print(df)