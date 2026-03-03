import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

df = pd.read_csv('data.csv')

X = df.drop('diagnosis', axis=1) 
y = df['diagnosis']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label='M')
recall = recall_score(y_test, y_pred, pos_label='M')
f1 = f1_score(y_test, y_pred, pos_label='M')

print("--- Model Değerlendirme Sonuçları ---")
print(f"Accuracy (Doğruluk) : {accuracy:.4f}")
print(f"Precision (Kesinlik): {precision:.4f}")
print(f"Recall (Duyarlılık) : {recall:.4f}")
print(f"F1-Score            : {f1:.4f}")

rapor = classification_report(y_test, y_pred)
temiz_rapor = '\n'.join([satir for satir in rapor.split('\n') if not any(x in satir for x in ['accuracy', 'macro avg', 'weighted avg'])])

print("\n--- Detayli Siniflandirma Raporu ---")
print(temiz_rapor)

cm = confusion_matrix(y_test, y_pred, labels=['B', 'M'])

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

x_labels = ['B (Iyi)', 'M (Kotu)']
y_labels = ['B (Iyi)', 'M (Kotu)']

_x = np.arange(len(x_labels))
_y = np.arange(len(y_labels))
_xx, _yy = np.meshgrid(_x, _y)
x, y = _xx.ravel(), _yy.ravel()

z = cm.ravel()
bottom = np.zeros_like(z)
width = depth = 0.5

cmap = plt.cm.Spectral
norm = plt.Normalize(z.min(), z.max())
colors = cmap(norm(z))

ax.bar3d(x, y, bottom, width, depth, z, color=colors, shade=True, alpha=0.9)

ax.set_xticks(_x + width/2)
ax.set_xticklabels(x_labels)
ax.set_yticks(_y + depth/2)
ax.set_yticklabels(y_labels)

ax.set_xlabel('Tahmin Edilen Sinif')
ax.set_ylabel('Gercek Sinif')
ax.set_zlabel('Veri Sayisi')
plt.title('Random Forest: Renkli 3D Karmasiklik Matrisi')

for i in range(len(z)):
    ax.text(x[i] + width/2, y[i] + depth/2, z[i] + (max(z)*0.05), 
            f"{z[i]}", color='black', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.show()