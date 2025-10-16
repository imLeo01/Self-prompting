import pandas as pd
import matplotlib.pyplot as plt
import json

# đọc kết quả self-prompting từ test.py
with open("scores.json", "r", encoding="utf-8") as f:
    scores = json.load(f)

# ================== DỮ LIỆU KẾT QUẢ ==================
data = [
    ["T5-SSM", "11B", "✓", "✗", 40.8, 34.8, 51.0, 42.2, "white"],
    ["REALM", "330M", "✓", "✓", 40.7, 40.4, 55.8, 45.6, "white"],
    ["DPR", "330M", "✓", "✓", 41.1, 41.5, 56.8, 46.5, "white"],
    ["RAG", "620M", "✓", "✓", 45.2, 44.5, 56.1, 48.6, "yellow"],
    ["Google+InstructGPT", "175B", "✗", "✓", 19.9, 27.8, 58.7, 35.5, "white"],
    ["DPR+InstructGPT", "175B", "✗", "✓", 20.1, 29.9, 55.3, 35.1, "white"],
    ["InstructGPT", "175B", "✗", "✗", 18.6, 20.9, 52.6, 30.7, "yellow"],
    ["Codex", "175B", "✗", "✗", 25.4, 27.1, 81.8, "N/A", "white"],
    ["GENREAD (InstructGPT)", "175B", "✗", "✗", 24.8, 28.2, 59.3, 37.4, "yellow"],
    ["RECITE (Codex)", "175B", "✗", "✗", "N/A", 35.8, 83.5, "N/A", "white"],

    # dòng kết quả thật từ self-prompting (Llama)
    ["Self-Prompting (Llama)", "7B", "✗", "✗",
     scores.get("WebQ", "N/A"),
     scores.get("NQ", "N/A"),
     scores.get("TriviaQA", "N/A"),
     scores.get("Avg", "N/A"),
     "lightgreen"],
]

columns = ["Model", "#Total Params", "Train Data", "External Corpus", "WebQ", "NQ", "TriviaQA", "Avg", "Color"]

df = pd.DataFrame(data, columns=columns)
df = df.fillna("N/A")

# Xuất ra CSV
df.to_csv("results.csv", index=False, encoding="utf-8-sig")
print("👉 File 'results.csv' đã được lưu.")

# ================== VẼ BẢNG ==================
fig, ax = plt.subplots(figsize=(12, 6))
ax.axis('off')

table = ax.table(
    cellText=df.drop(columns="Color").values,
    colLabels=df.drop(columns="Color").columns,
    cellLoc='center',
    loc='center'
)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.2)

# tô màu
for i, color in enumerate(df["Color"], start=1):
    for j in range(len(columns)-1):
        table[(i, j)].set_facecolor(color)

for j in range(len(columns)-1):
    table[(0, j)].set_facecolor("#b0b0b0")

for key, cell in table.get_celld().items():
    cell.set_edgecolor("black")
    cell.set_linewidth(0.6)

# Kẻ đường ngang phân nhóm
group_rows = [1, 2+1, 4+1, 6+1, 10+1]
for r in group_rows:
    for c in range(len(columns)-1):
        table[(r, c)].set_linewidth(1.5)

plt.title("📊 KẾT QUẢ SO SÁNH MÔ HÌNH", fontsize=14, weight="bold")
plt.tight_layout()

plt.savefig("results_table.png", dpi=300, bbox_inches="tight")
plt.savefig("results_table.pdf", bbox_inches="tight")

print("👉 Đã lưu bảng dưới dạng 'results_table.png' và 'results_table.pdf'.")
plt.show()
