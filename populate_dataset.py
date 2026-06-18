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

def generate_full_csv(file_path):
    rows = ["Repuesto,Fecha"]
    
    # Generar al menos 15 registros por cada repuesto
    for part_idx, part_name in enumerate(SPARE_PARTS):
        for _ in range(18): # 18 por repuesto para estar seguros
            # Lógica estacional para que el dataset tenga sentido
            if part_idx % 3 == 0: # Lluvia
                month = random.choice([1, 2, 3, 11, 12])
            elif part_idx % 3 == 1: # Frío
                month = random.choice([6, 7, 8])
            else: # Templado
                month = random.choice([4, 5, 9, 10])
            
            day = random.randint(1, 28)
            year = 2025
            date_str = f"{year}-{month:02d}-{day:02d}"
            rows.append(f"{part_name},{date_str}")
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(rows))
    print(f"Dataset generado exitosamente en {file_path} con {len(rows)-1} registros.")

if __name__ == "__main__":
    generate_full_csv("ia2v2/dataset.csv")
