import tkinter as tk
from tkinter import ttk, messagebox
import threading

from src.logic import train_model, predict, predict_best_time
from src.data_utils import SPARE_PARTS, MONTH_NAMES, get_season


class SalesPredictionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Predicción de Ventas - Repuestos de Motos")
        self.root.geometry("760x640")
        self.root.minsize(760, 640)
        self.root.resizable(False, False)
        self.root.configure(bg="#eef1f5")

        self.model = None
        self.palette = {
            "bg": "#eef1f5",
            "surface": "#ffffff",
            "surface_alt": "#f7f9fc",
            "border": "#d8dee8",
            "text": "#1f2937",
            "muted": "#667085",
            "primary": "#1f5f8b",
            "primary_dark": "#164a6d",
            "success": "#217a48",
            "warning": "#a15c07",
        }

        self.style = ttk.Style()
        self.style.theme_use("clam")
        self.configure_styles()

        self.setup_ui()
        self.start_training_thread()

    def configure_styles(self):
        self.style.configure("App.TFrame", background=self.palette["bg"])
        self.style.configure("Panel.TFrame", background=self.palette["surface"])
        self.style.configure("TFrame", background=self.palette["surface"])
        self.style.configure(
            "TLabel",
            background=self.palette["surface"],
            foreground=self.palette["text"],
            font=("Segoe UI", 10),
        )
        self.style.configure(
            "Muted.TLabel",
            background=self.palette["surface"],
            foreground=self.palette["muted"],
            font=("Segoe UI", 9),
        )
        self.style.configure(
            "Header.TLabel",
            background=self.palette["bg"],
            foreground=self.palette["text"],
            font=("Segoe UI", 17, "bold"),
        )
        self.style.configure(
            "Subtitle.TLabel",
            background=self.palette["bg"],
            foreground=self.palette["muted"],
            font=("Segoe UI", 10),
        )
        self.style.configure(
            "Status.TLabel",
            background=self.palette["bg"],
            foreground=self.palette["warning"],
            font=("Segoe UI", 9, "bold"),
        )
        self.style.configure(
            "Section.TLabelframe",
            background=self.palette["surface"],
            bordercolor=self.palette["border"],
            relief="solid",
        )
        self.style.configure(
            "Section.TLabelframe.Label",
            background=self.palette["surface"],
            foreground=self.palette["text"],
            font=("Segoe UI", 10, "bold"),
        )
        self.style.configure(
            "Primary.TButton",
            font=("Segoe UI", 10, "bold"),
            foreground="#ffffff",
            background=self.palette["primary"],
            borderwidth=0,
            padding=(14, 8),
        )
        self.style.map(
            "Primary.TButton",
            background=[("active", self.palette["primary_dark"]), ("disabled", "#9aa8b5")],
        )
        self.style.configure("TCombobox", padding=6, fieldbackground="#ffffff", background="#ffffff")
        self.style.configure(
            "Treeview",
            rowheight=27,
            font=("Segoe UI", 10),
            background="#ffffff",
            fieldbackground="#ffffff",
            foreground=self.palette["text"],
            bordercolor=self.palette["border"],
        )
        self.style.configure(
            "Treeview.Heading",
            font=("Segoe UI", 10, "bold"),
            background=self.palette["surface_alt"],
            foreground=self.palette["text"],
            padding=6,
        )
        self.style.map(
            "Treeview",
            background=[("selected", "#d7e8f5")],
            foreground=[("selected", self.palette["text"])],
        )
        self.style.configure(
            "Value.TLabel",
            background=self.palette["surface"],
            foreground=self.palette["text"],
            font=("Segoe UI", 12, "bold"),
        )

    def setup_ui(self):
        main_frame = ttk.Frame(self.root, style="App.TFrame", padding=(18, 16, 18, 18))
        main_frame.pack(fill="both", expand=True)

        header_frame = ttk.Frame(main_frame, style="App.TFrame")
        header_frame.pack(fill="x")
        ttk.Label(header_frame, text="Predicción de Ventas", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            header_frame,
            text="Sistema de consulta para demanda de repuestos de motocicleta",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 8))

        self.status_label = ttk.Label(
            header_frame,
            text="Cargando y entrenando modelo...",
            style="Status.TLabel",
        )
        self.status_label.pack(anchor="w")

        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill="both", expand=True, pady=(14, 0))

        self.setup_month_tab()
        self.setup_part_tab()

        self.notebook.state(["disabled"])

    def setup_month_tab(self):
        self.tab_month = ttk.Frame(self.notebook, style="Panel.TFrame", padding=(22, 20, 22, 22))
        self.notebook.add(self.tab_month, text="Fecha -> Repuestos")
        self.tab_month.columnconfigure(0, weight=1)
        self.tab_month.rowconfigure(1, weight=1)

        controls_month = ttk.Frame(self.tab_month, style="Panel.TFrame")
        controls_month.grid(row=0, column=0, sticky="ew")
        controls_month.columnconfigure(1, weight=1)

        ttk.Label(controls_month, text="Mes de consulta:").grid(row=0, column=0, sticky="w", padx=(0, 12))
        self.month_var = tk.StringVar()
        self.month_combo = ttk.Combobox(
            controls_month,
            textvariable=self.month_var,
            values=MONTH_NAMES,
            state="readonly",
            width=24,
        )
        self.month_combo.grid(row=0, column=1, sticky="w")
        self.month_combo.current(0)

        ttk.Button(
            controls_month,
            text="Predecir demanda",
            style="Primary.TButton",
            command=self.on_predict_parts,
        ).grid(row=0, column=2, sticky="e")

        self.month_result_frame = ttk.LabelFrame(
            self.tab_month,
            text="Resultados de demanda",
            style="Section.TLabelframe",
            padding=(14, 12),
        )
        self.month_result_frame.grid(row=1, column=0, sticky="nsew", pady=(18, 0))
        self.month_result_frame.grid_propagate(False)
        self.month_result_frame.configure(width=700, height=420)
        self.month_result_frame.columnconfigure(0, weight=1)
        self.month_result_frame.rowconfigure(1, weight=1)

        self.month_summary_var = tk.StringVar(value="Seleccione un mes y ejecute la consulta.")
        ttk.Label(
            self.month_result_frame,
            textvariable=self.month_summary_var,
            style="Muted.TLabel",
        ).grid(row=0, column=0, sticky="w", pady=(0, 10))

        table_frame = ttk.Frame(self.month_result_frame, style="Panel.TFrame")
        table_frame.grid(row=1, column=0, sticky="nsew")
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)

        self.month_result_table = ttk.Treeview(
            table_frame,
            columns=("part", "probability"),
            show="headings",
            height=12,
            selectmode="none",
        )
        self.month_result_table.heading("part", text="Repuesto")
        self.month_result_table.heading("probability", text="Demanda estimada")
        self.month_result_table.column("part", width=470, anchor="w", stretch=True)
        self.month_result_table.column("probability", width=150, anchor="center", stretch=False)
        self.month_result_table.grid(row=0, column=0, sticky="nsew")

        self.month_scrollbar = ttk.Scrollbar(
            table_frame,
            orient="vertical",
            command=self.month_result_table.yview,
        )
        self.month_scrollbar.grid(row=0, column=1, sticky="ns")
        self.month_result_table.configure(yscrollcommand=self.month_scrollbar.set)

    def setup_part_tab(self):
        self.tab_part = ttk.Frame(self.notebook, style="Panel.TFrame", padding=(22, 20, 22, 22))
        self.notebook.add(self.tab_part, text="Repuesto -> Temporada")
        self.tab_part.columnconfigure(0, weight=1)
        self.tab_part.rowconfigure(1, weight=1)

        controls_part = ttk.Frame(self.tab_part, style="Panel.TFrame")
        controls_part.grid(row=0, column=0, sticky="ew")
        controls_part.columnconfigure(1, weight=1)

        ttk.Label(controls_part, text="Repuesto:").grid(row=0, column=0, sticky="w", padx=(0, 12))
        self.part_var = tk.StringVar()
        self.part_combo = ttk.Combobox(
            controls_part,
            textvariable=self.part_var,
            values=SPARE_PARTS,
            state="readonly",
            width=34,
        )
        self.part_combo.grid(row=0, column=1, sticky="w")
        self.part_combo.current(0)

        ttk.Button(
            controls_part,
            text="Consultar temporada",
            style="Primary.TButton",
            command=self.on_predict_time,
        ).grid(row=0, column=2, sticky="e")

        self.part_result_frame = ttk.LabelFrame(
            self.tab_part,
            text="Mejor temporada de venta",
            style="Section.TLabelframe",
            padding=(18, 16),
        )
        self.part_result_frame.grid(row=1, column=0, sticky="nsew", pady=(18, 0))
        self.part_result_frame.grid_propagate(False)
        self.part_result_frame.configure(width=700, height=260)
        self.part_result_frame.columnconfigure(1, weight=1)

        self.best_part_var = tk.StringVar(value="Sin consulta")
        self.best_month_var = tk.StringVar(value="-")
        self.best_season_var = tk.StringVar(value="-")
        self.best_probability_var = tk.StringVar(value="-")

        self.add_result_row(self.part_result_frame, 0, "Repuesto seleccionado", self.best_part_var)
        self.add_result_row(self.part_result_frame, 1, "Mes recomendado", self.best_month_var)
        self.add_result_row(self.part_result_frame, 2, "Temporada", self.best_season_var)
        self.add_result_row(self.part_result_frame, 3, "Probabilidad estimada", self.best_probability_var)

    def add_result_row(self, parent, row, label, variable):
        ttk.Label(parent, text=label, style="Muted.TLabel").grid(
            row=row,
            column=0,
            sticky="w",
            pady=9,
            padx=(0, 28),
        )
        ttk.Label(parent, textvariable=variable, style="Value.TLabel").grid(
            row=row,
            column=1,
            sticky="w",
            pady=9,
        )

    def start_training_thread(self):
        t = threading.Thread(target=self.train_model_worker)
        t.daemon = True
        t.start()

    def train_model_worker(self):
        try:
            self.model = train_model(epochs=100)
            self.root.after(0, self.on_training_finished)
        except Exception as e:
            error_msg = str(e)
            self.root.after(0, lambda: messagebox.showerror("Error", f"Error durante el entrenamiento: {error_msg}"))

    def on_training_finished(self):
        self.status_label.config(text="Modelo listo para consultas", foreground=self.palette["success"])
        self.notebook.state(["!disabled"])

    def on_predict_parts(self):
        month_idx = self.month_combo.current() + 1
        season = get_season(month_idx)
        predictions = predict(self.model, month_idx)

        self.month_summary_var.set(
            f"Temporada en Cochabamba: {season}. Predicción de demanda para todos los repuestos."
        )
        self.month_result_table.delete(*self.month_result_table.get_children())
        for part, prob in predictions:
            self.month_result_table.insert("", "end", values=(part, f"{prob * 100:.2f}%"))

    def on_predict_time(self):
        part_name = self.part_var.get()
        month, prob = predict_best_time(self.model, part_name)

        if month != -1:
            month_name = MONTH_NAMES[month - 1]
            season = get_season(month)
            self.best_part_var.set(part_name)
            self.best_month_var.set(month_name)
            self.best_season_var.set(season)
            self.best_probability_var.set(f"{prob * 100:.2f}%")
        else:
            self.best_part_var.set(part_name)
            self.best_month_var.set("No disponible")
            self.best_season_var.set("No disponible")
            self.best_probability_var.set("No disponible")


if __name__ == "__main__":
    root = tk.Tk()
    app = SalesPredictionGUI(root)
    root.mainloop()
