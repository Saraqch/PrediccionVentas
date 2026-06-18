import sys
import os
import tkinter as tk
from tkinter import ttk, messagebox
import threading

# Add ia2v2 to path for imports
sys.path.append(os.path.join(os.getcwd(), 'ia2v2'))

from src.logic import train_model, predict, predict_best_time
from src.data_utils import SPARE_PARTS, MONTH_NAMES, get_season

class SalesPredictionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("LSTM Sales Predictor - Repuestos de Motos")
        self.root.geometry("600x600")
        self.root.resizable(False, False)
        
        self.model = None
        
        # Style
        self.style = ttk.Style()
        self.style.configure("TFrame", background="#f0f0f0")
        self.style.configure("TLabel", background="#f0f0f0", font=("Segoe UI", 10))
        self.style.configure("Header.TLabel", font=("Segoe UI", 14, "bold"))
        self.style.configure("Result.TLabel", font=("Segoe UI", 11, "italic"), foreground="#2c3e50")
        
        self.setup_ui()
        self.start_training_thread()

    def setup_ui(self):
        # Header
        header_frame = ttk.Frame(self.root, padding="10")
        header_frame.pack(fill="x")
        ttk.Label(header_frame, text="Predicción de Ventas", style="Header.TLabel").pack(pady=5)
        
        self.status_label = ttk.Label(header_frame, text="Cargando y entrenando modelo...", foreground="orange")
        self.status_label.pack()

        # Notebook (Tabs)
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=10)

        # Tab 1: Month to Parts
        self.tab_month = ttk.Frame(self.notebook, padding="20")
        self.notebook.add(self.tab_month, text="Fecha -> Repuestos")
        
        ttk.Label(self.tab_month, text="Seleccione un mes:").grid(row=0, column=0, sticky="w", pady=5)
        self.month_var = tk.StringVar()
        self.month_combo = ttk.Combobox(self.tab_month, textvariable=self.month_var, values=MONTH_NAMES, state="readonly")
        self.month_combo.grid(row=0, column=1, padx=10, pady=5)
        self.month_combo.current(0)
        
        ttk.Button(self.tab_month, text="Predecir Demanda", command=self.on_predict_parts).grid(row=1, column=0, columnspan=2, pady=15)
        
        self.month_result_frame = ttk.LabelFrame(self.tab_month, text="Resultados", padding="10")
        self.month_result_frame.grid(row=2, column=0, columnspan=2, sticky="nsew")
        
        # Add a Canvas and Scrollbar for results
        self.month_canvas = tk.Canvas(self.month_result_frame, background="#f0f0f0", borderwidth=0, highlightthickness=0)
        self.month_scrollbar = ttk.Scrollbar(self.month_result_frame, orient="vertical", command=self.month_canvas.yview)
        self.month_scrollable_frame = ttk.Frame(self.month_canvas)

        self.month_scrollable_frame.bind(
            "<Configure>",
            lambda e: self.month_canvas.configure(scrollregion=self.month_canvas.bbox("all"))
        )

        self.month_canvas.create_window((0, 0), window=self.month_scrollable_frame, anchor="nw")
        self.month_canvas.configure(yscrollcommand=self.month_scrollbar.set)

        self.month_canvas.pack(side="left", fill="both", expand=True)
        self.month_scrollbar.pack(side="right", fill="y")

        self.month_result_label = ttk.Label(self.month_scrollable_frame, text="Esperando consulta...", style="Result.TLabel")
        self.month_result_label.pack(pady=5)

        # Tab 2: Part to Month
        self.tab_part = ttk.Frame(self.notebook, padding="20")
        self.notebook.add(self.tab_part, text="Repuesto -> Temporada")
        
        ttk.Label(self.tab_part, text="Seleccione un repuesto:").grid(row=0, column=0, sticky="w", pady=5)
        self.part_var = tk.StringVar()
        self.part_combo = ttk.Combobox(self.tab_part, textvariable=self.part_var, values=SPARE_PARTS, state="readonly")
        self.part_combo.grid(row=0, column=1, padx=10, pady=5)
        self.part_combo.current(0)
        
        ttk.Button(self.tab_part, text="Ver Mejor Momento", command=self.on_predict_time).grid(row=1, column=0, columnspan=2, pady=15)
        
        self.part_result_frame = ttk.LabelFrame(self.tab_part, text="Mejor Temporada", padding="10")
        self.part_result_frame.grid(row=2, column=0, columnspan=2, sticky="nsew")
        self.part_result_label = ttk.Label(self.part_result_frame, text="Esperando consulta...", style="Result.TLabel")
        self.part_result_label.pack()

        # Disable notebook until model is ready
        self.notebook.state(['disabled'])

    def start_training_thread(self):
        t = threading.Thread(target=self.train_model_worker)
        t.daemon = True
        t.start()

    def train_model_worker(self):
        try:
            self.model = train_model(epochs=100)
            self.root.after(0, self.on_training_finished)
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Error durante el entrenamiento: {e}"))

    def on_training_finished(self):
        self.status_label.config(text="Modelo Listo ✅", foreground="green")
        self.notebook.state(['!disabled'])

    def on_predict_parts(self):
        month_idx = self.month_combo.current() + 1
        season = get_season(month_idx)
        predictions = predict(self.model, month_idx)
        
        res_text = f"Temporada en Cochabamba: {season}\n\nPredicción de demanda para todos los repuestos:\n"
        for part, prob in predictions:
            res_text += f"• {part}: {prob*100:.2f}%\n"
            
        self.month_result_label.config(text=res_text)

    def on_predict_time(self):
        part_name = self.part_var.get()
        month, prob = predict_best_time(self.model, part_name)
        
        if month != -1:
            month_name = MONTH_NAMES[month-1]
            season = get_season(month)
            res_text = (f"El mejor momento para vender '{part_name}' es:\n\n"
                        f"Mes: {month_name}\n"
                        f"Temporada: {season}\n"
                        f"Probabilidad: {prob*100:.2f}%")
        else:
            res_text = "No se pudo determinar el mejor momento."
            
        self.part_result_label.config(text=res_text)

if __name__ == "__main__":
    root = tk.Tk()
    app = SalesPredictionGUI(root)
    root.mainloop()
