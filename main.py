import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter.scrolledtext import ScrolledText
import ttkbootstrap as ttk
from llama_cpp import Llama

# ================== CẤU HÌNH MODEL ==================
MODEL_PATH = r"D:\lm\.lmstudio\models\unsloth\Llama-4-Maverick-17B-128E-Instruct-GGUF\Llama-4-Maverick-17B-128E-Instruct-UD-TQ1_0.gguf"

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=2,
    n_batch=512,
    n_gpu_layers=-1,
    gpu_reserve=1024
)

def self_prompting(question):
    big_prompt = f"""
Bạn là một trợ lý AI thông minh. Trả lời theo định dạng sau:
- Câu hỏi: {question}
- Prompt phụ: tạo ra một câu hỏi phụ liên quan và trả lời ngắn gọn bằng ý chính.
- Ý chính: liệt kê các ý quan trọng cần trả lời.
- Kết quả cuối: viết câu trả lời hoàn chỉnh dựa trên các ý chính.
"""
    output = llm(big_prompt, max_tokens=300, temperature=0.7, top_p=0.9)
    return output["choices"][0]["text"].strip()

# ================== GUI ==================
def run_self_prompting():
    question = entry_question.get("1.0", tk.END).strip()
    if not question:
        messagebox.showwarning("⚠ Lỗi", "Bạn chưa nhập câu hỏi!")
        return

    text_output.delete("1.0", tk.END)
    text_output.insert(tk.END, "⏳ Đang xử lý...\n")

    def worker():
        result = self_prompting(question)
        text_output.delete("1.0", tk.END)
        text_output.insert(tk.END, result)

    threading.Thread(target=worker).start()

def save_result():
    result = text_output.get("1.0", tk.END).strip()
    if not result:
        messagebox.showwarning("⚠ Lỗi", "Chưa có kết quả để lưu!")
        return
    file_path = filedialog.asksaveasfilename(defaultextension=".txt",
                                             filetypes=[("Text files", "*.txt")])
    if file_path:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(result)
        messagebox.showinfo("✅ Thành công", f"Đã lưu kết quả vào {file_path}")

# ================== MAIN WINDOW ==================
app = ttk.Window(themename="superhero")  # có thể đổi: cosmo, lumen, flatly, darkly...
app.title("✨ Self-Prompting với Llama ✨")
app.geometry("800x600")

# Nhãn nhập câu hỏi
label_q = ttk.Label(app, text="Nhập câu hỏi:", font=("Segoe UI", 12, "bold"))
label_q.pack(anchor="w", padx=10, pady=5)

# Ô nhập câu hỏi
entry_question = tk.Text(app, height=4, wrap=tk.WORD, font=("Segoe UI", 11))
entry_question.pack(fill="x", padx=10, pady=5)

# Nút chạy
btn_run = ttk.Button(app, text="🚀 Chạy Self-Prompting", command=run_self_prompting, bootstyle="info-outline")
btn_run.pack(pady=5)

# Nhãn kết quả
label_out = ttk.Label(app, text="Kết quả:", font=("Segoe UI", 12, "bold"))
label_out.pack(anchor="w", padx=10, pady=5)

# Ô hiển thị kết quả
text_output = ScrolledText(app, height=18, wrap=tk.WORD, font=("Consolas", 11))
text_output.pack(fill="both", expand=True, padx=10, pady=5)

# Nút lưu
btn_save = ttk.Button(app, text="💾 Lưu kết quả", command=save_result, bootstyle="success-outline")
btn_save.pack(pady=5)

app.mainloop()
