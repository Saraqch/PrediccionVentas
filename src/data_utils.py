import random
import os

SPARE_PARTS = [
    "Neumáticos", "Bujías", "Aceite", "Pastillas de Freno", 
    "Kit de Arrastre", "Filtro de Aire", "Batería", "Luces",
    "Amortiguadores", "Cadena de Transmisión", "Carburador", "Disco de Freno",
    "Espejos", "Manubrio", "Pedal de Cambio", "Radiador",
    "Retenes de Horquilla", "Rodamientos de Rueda", "Sensor de Oxígeno", "Tanque de Gasolina",
    "Válvulas de Admisión", "Zapata de Freno", "Bobina de Encendido", "Cables de Acelerador",
    "Chicote de Embrague", "Empaquetaduras", "Estribos", "Guardabarros"
]

SEASONS = ["Lluvia", "Frío", "Templado"]

MONTH_NAMES = [
    "Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio",
    "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"
]

def get_season(month):
    if month in [11, 12, 1, 2, 3]:
        return "Lluvia"
    elif month in [6, 7, 8]:
        return "Frío"
    else:
        return "Templado"

def encode_input(month):
    # One-hot month (12) + One-hot season (3)
    month_vec = [[0.0] for _ in range(12)]
    month_vec[month - 1] = [1.0]
    
    season = get_season(month)
    season_vec = [[0.0] for _ in range(3)]
    season_vec[SEASONS.index(season)] = [1.0]
    
    return month_vec + season_vec

def load_data_from_csv(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"El archivo {file_path} es obligatorio.")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()[1:] # skip header
        
    raw_data = []
    for line in lines:
        try:
            parts = line.strip().split(',')
            if len(parts) < 2: continue
            part, date_str = parts[0], parts[1]
            if part in SPARE_PARTS:
                month = int(date_str.split('-')[1])
                raw_data.append((month, part))
        except(ValueError, IndexError):
            continue
             
            
    if not raw_data:
        raise ValueError("El dataset está vacío o no contiene repuestos válidos.")

    data = []
    for month, part in raw_data:
        sequence = []
        for i in range(-2, 1):
            m = (month + i - 1) % 12 + 1
            sequence.append(encode_input(m))
        
        target_vec = [[0.0] for _ in range(len(SPARE_PARTS))]
        target_vec[SPARE_PARTS.index(part)] = [1.0]
        data.append((sequence, target_vec))
        
    return data
