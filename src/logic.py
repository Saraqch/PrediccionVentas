from src.models.lstm import LSTM
from src.losses import cross_entropy_loss, cross_entropy_loss_der
from src.activations import softmax
from src.adam_optimizer import AdamOptimizer
from src.data_utils import SPARE_PARTS, SEASONS, MONTH_NAMES, get_season, encode_input, load_data_from_csv
import random

def train_model(epochs=100):
    print("Cargando datos del dataset...")
    # Carga estricta desde CSV
    full_dataset = load_data_from_csv("ia2v2/dataset.csv")
    
    # input_size = 15 (12 months + 3 seasons)
    # hidden_size = 32 (Equilibrio entre velocidad y precisión para 28 repuestos)
    output_size = len(SPARE_PARTS)
    model = LSTM(input_size=15, hidden_size=32, output_size=output_size)
    optimizer = AdamOptimizer(model.params, lr=0.01)
    
    print(f"Iniciando entrenamiento optimizado ({epochs} épocas)...")
    for epoch in range(epochs):
        total_loss = 0
        # Muestreo aumentado para mejorar la confianza de la predicción
        sample_size = min(250, len(full_dataset))
        dataset_sample = random.sample(full_dataset, sample_size)
        
        for sequence, target in dataset_sample:
            # Forward
            raw_output = model.forward(sequence)
            y_pred = softmax(raw_output)
            
            # Loss
            loss = cross_entropy_loss(y_pred, target)
            total_loss += loss
            
            # Backward
            dy = cross_entropy_loss_der(y_pred, target)
            grads = model.backward(dy)
            
            # Update
            optimizer.step(model.params, grads)
            
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Época {epoch+1}/{epochs}, Pérdida: {total_loss/sample_size:.4f}")
            
    return model

def predict(model, month):
    # Prepare sequence for the given month (e.g. m-2, m-1, m)
    sequence = []
    for i in range(-2, 1):
        m = (month + i - 1) % 12 + 1
        sequence.append(encode_input(m))
    
    raw_output = model.forward(sequence)
    probabilities = softmax(raw_output)
    
    # Sort parts by probability
    parts_with_probs = []
    for i, prob in enumerate(probabilities):
        parts_with_probs.append((SPARE_PARTS[i], prob[0]))
    
    parts_with_probs.sort(key=lambda x: x[1], reverse=True)
    return parts_with_probs

def predict_best_time(model, part_name):
    """
    Escanea todos los meses para encontrar cuándo un repuesto específico 
    tiene la mayor probabilidad de venta según la LSTM.
    """
    best_month = -1
    max_prob = -1.0
    
    for m in range(1, 13):
        predictions = predict(model, m)
        # Buscar el repuesto en las predicciones
        for part, prob in predictions:
            if part.lower() == part_name.lower():
                if prob > max_prob:
                    max_prob = prob
                    best_month = m
                break
                
    return best_month, max_prob
