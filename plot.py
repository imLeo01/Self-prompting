import pandas as pd
import matplotlib.pyplot as plt

# Nếu bạn có file CSV kết quả
# ví dụ: Model,WebQ,NQ,TriviaQA,Avg
#        T5-SSM,40.8,34.8,51.0,42.2
#        REALM,40.7,40.4,55.8,45.6
#        Self-Prompting (Llama),100.0,50.0,100.0,83.3
df = pd.read_csv("results.csv")

# Vẽ biểu đồ so sánh theo từng dataset
datasets = ["WebQ", "NQ", "TriviaQA"]

plt.figure(figsize=(10, 6))
for dataset in datasets:
    plt.bar(df["Model"], df[dataset], label=dataset, alpha=0.7)

plt.title("So sánh kết quả giữa các mô hình")
plt.xlabel("Mô hình")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig("comparison_chart.png", dpi=300)
plt.show()
