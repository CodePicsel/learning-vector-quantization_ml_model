import numpy as np
import pandas as pd
import re 
import shutil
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
# df.to_csv(csv_path, index=False)
# print(df)

X_values = df[['weight_g', 'color_score', 'texture_score']].values
mins = X_values.min(axis=0)
maxs = X_values.max(axis=0)
# print(f'min: {mins} ; maxs: {maxs}')
X_scaled = (X_values-mins)/(maxs-mins + 1e-9)

indices = np.random.permutation(len(X_scaled))
train_idx = indices[:int(.8 * len(indices))]
test_idx = indices[int(.8*len(indices)):]

X_train, y_train = X_scaled[train_idx], y[train_idx]
X_test, y_test = X_scaled[test_idx], y[test_idx]

class LVQ:
    def __init__(self, n_prototypes_per_class=1, lr=0.05, epochs=30, decay=0.99, random_state=None): 
        self.n_prototypes_per_class = n_prototypes_per_class
        self.lr = lr
        self.epochs = epochs
        self.decay = decay
        self.random_state = random_state
        self.prototypes= None
        self.proto_labels = None

    def _init_prototypes(self, x, y):
        rng = np.random.RandomState(self.random_state)
        classes = np.unique(y)
        prototypes = []
        labels = []
        for c in classes:
            Xc = x[y == c]
            for i in range(self.n_prototypes_per_class):
                idx = rng.randint(0, Xc.shape[0])
                prototypes.append(Xc[idx].copy())
                labels.append(c)
        self.prototypes= np.vstack(prototypes)
        self.proto_labels = np.array(labels)

    def fit(self, X, y):
        X = X.astype(float)
        y = np.array(y)
        self._init_prototypes(X, y)
        alpha = self.lr
        n=X.shape[0]
        for ep in range(self.epochs):
            idx = np.random.permutation(n)
            for i in idx:
                xi = X[i]
                yi = y[i]
                dists = np.linalg.norm(self.prototypes-xi, axis=1)
                j=np.argmin(dists)
                if self.proto_labels[j] == yi:
                    self.prototypes[j]+=alpha * (xi-self.prototypes[j])
                else:
                    self.prototypes[j] -= alpha*(xi-self.prototypes[j])
            alpha *= self.decay
        return self

    def predict(self, X):
        X=X.astype(float)
        preds=[]
        for xi in X:
            dists = np.linalg.norm(self.prototypes-xi, axis=1)
            j=np.argmin(dists)
            preds.append(self.proto_labels[j])
        return np.array(preds)

    def save(self, path):
        np.savez(path, prototypes=self.prototypes, proto_labels=self.proto_labels)

lvq = LVQ(n_prototypes_per_class=1, lr=0.1, epochs=40, decay=0.98, random_state=1)
lvq.fit(X_train, y_train)

train_acc = (lvq.predict(X_train) == y_train).mean()
test_acc = (lvq.predict(X_test) == y_test).mean()
print(f"Train accurarcy: {train_acc*100:.1f}%")
print(f"Test accurarcy: {test_acc*100:.1f}%")


def save_prototypes_versioned(prototypes, proto_labels,
                              save_dir='data',
                              base_name='lvq_fruits_prototypes',
                              keep_latest=True,
                              version_digits=3):
    os.makedirs(save_dir, exist_ok=True)
    pattern = re.compile(r'^'+re.escape(base_name) + r'_v(\d{'+str(version_digits)+r'})\.npz$')
    max_v=0
    for fn in os.listdir(save_dir):
        m=pattern.match(fn)
        if m:
            try:
                v=int(m.group(1))
                if v>max_v:
                    max_v=v
            except ValueError:
                pass
    next_v = max_v+1
    ver_str = str(next_v).zfill(version_digits)
    versioned_fname = f"{base_name}_v{ver_str}.npz"
    versioned_path = os.path.join(save_dir, versioned_fname)
    np.savez(versioned_path, prototypes=prototypes, proto_labels=proto_labels)
    if keep_latest:
        latest_path = os.path.join(save_dir, f"{base_name}_latest.npz")
        shutil.copyfile(versioned_path, latest_path)
    return versioned_path

model_path = save_prototypes_versioned(lvq.prototypes, lvq.proto_labels,
                                       save_dir='data',
                                        base_name='lvq_fruits_prototypes',
                                         keep_latest=True)
print("Saved versioned prototypes to:", model_path)
print("Also updated latest copyat: ", os.path.join('data', 'lvq_fruits_prototypes_latest.npz'))

