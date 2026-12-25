import matplotlib.pyplot as plt
import numpy as np

# Metric
metrics = ['Dice', 'IoU', 'Precision', 'Recall']

# Giá trị trước tinh chỉnh
before = [0.8248, 0.7449, 0.8975, 0.7895]

# Giá trị sau tinh chỉnh
after = [0.8530, 0.7667, 0.9177, 0.8228]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(10,6))
rects1 = ax.bar(x - width/2, before, width, label='Trên tập val', color='blue')
rects2 = ax.bar(x + width/2, after, width, label='Trên tập test', color='red')

# Thêm giá trị trên cột
for rects in [rects1, rects2]:
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0,3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

ax.set_ylabel('Giá trị')
ax.set_title('So sánh các metric trên tập val với tập test', fontsize = 20)
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
plt.ylim(0,1.05)


plt.show()