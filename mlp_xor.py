import math
import random

def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))

def sigmoid_derivative(a):
    return a * (1.0 - a)

class MLP_XOR:
    def __init__(self, eta=0.5, use_custom_weights=True):
        self.eta = eta
        if use_custom_weights:
            self.w_h1_1 = 0.5
            self.w_h1_2 = 0.2
            self.b_h1 = 0.1
            
            self.w_h2_1 = 0.3
            self.w_h2_2 = 0.4
            self.b_h2 = 0.2
            
            self.w_o_1 = 0.1
            self.w_o_2 = -0.2
            self.b_o = 0.3
        else:
            random.seed(42)
            self.w_h1_1 = random.uniform(-1.0, 1.0)
            self.w_h1_2 = random.uniform(-1.0, 1.0)
            self.b_h1 = random.uniform(-1.0, 1.0)
            
            self.w_h2_1 = random.uniform(-1.0, 1.0)
            self.w_h2_2 = random.uniform(-1.0, 1.0)
            self.b_h2 = random.uniform(-1.0, 1.0)
            
            self.w_o_1 = random.uniform(-1.0, 1.0)
            self.w_o_2 = random.uniform(-1.0, 1.0)
            self.b_o = random.uniform(-1.0, 1.0)

    def forward(self, x1, x2):
        u_h1 = self.w_h1_1 * x1 + self.w_h1_2 * x2 + self.b_h1
        a_h1 = sigmoid(u_h1)
        
        u_h2 = self.w_h2_1 * x1 + self.w_h2_2 * x2 + self.b_h2
        a_h2 = sigmoid(u_h2)
        
        u_o = self.w_o_1 * a_h1 + self.w_o_2 * a_h2 + self.b_o
        a_o = sigmoid(u_o)
        
        return u_h1, a_h1, u_h2, a_h2, u_o, a_o

    def train_step_verbose(self, x1, x2, target):
        print("\n--- PASSO DETALHADO (FORWARD E BACKPROPAGATION) ---")
        print(f"Padrão: Entrada = ({x1}, {x2}) | Alvo = {target}")
        
        u_h1, a_h1, u_h2, a_h2, u_o, a_o = self.forward(x1, x2)
        
        print("Propagação Direta (Forward Pass):")
        print(f"  Neurônio h1: u_h1 = {self.w_h1_1}*{x1} + {self.w_h1_2}*{x2} + {self.b_h1} = {u_h1:.4f}")
        print(f"               a_h1 = σ({u_h1:.4f}) = {a_h1:.4f}")
        print(f"  Neurônio h2: u_h2 = {self.w_h2_1}*{x1} + {self.w_h2_2}*{x2} + {self.b_h2} = {u_h2:.4f}")
        print(f"               a_h2 = σ({u_h2:.4f}) = {a_h2:.4f}")
        print(f"  Neurônio o:  u_o  = {self.w_o_1}*{a_h1:.4f} + ({self.w_o_2})*{a_h2:.4f} + {self.b_o} = {u_o:.4f}")
        print(f"               a_o  = σ({u_o:.4f}) = {a_o:.4f}")
        
        delta_o = (target - a_o) * sigmoid_derivative(a_o)
        delta_h1 = sigmoid_derivative(a_h1) * (delta_o * self.w_o_1)
        delta_h2 = sigmoid_derivative(a_h2) * (delta_o * self.w_o_2)
        
        print("\nRetropropagação (Backward Pass):")
        print(f"  Gradiente da saída (delta_o): ({target} - {a_o:.4f}) * {a_o:.4f} * (1 - {a_o:.4f}) = {delta_o:.4f}")
        print(f"  Gradiente h1 (delta_h1): {a_h1:.4f} * (1 - {a_h1:.4f}) * ({delta_o:.4f} * {self.w_o_1}) = {delta_h1:.4f}")
        print(f"  Gradiente h2 (delta_h2): {a_h2:.4f} * (1 - {a_h2:.4f}) * ({delta_o:.4f} * {self.w_o_2}) = {delta_h2:.4f}")
        
        dw_o_1 = self.eta * delta_o * a_h1
        dw_o_2 = self.eta * delta_o * a_h2
        db_o = self.eta * delta_o
        
        dw_h1_1 = self.eta * delta_h1 * x1
        dw_h1_2 = self.eta * delta_h1 * x2
        db_h1 = self.eta * delta_h1
        
        dw_h2_1 = self.eta * delta_h2 * x1
        dw_h2_2 = self.eta * delta_h2 * x2
        db_h2 = self.eta * delta_h2
        
        print("\nAjustes de Pesos Calculados (Delta w):")
        print(f"  Saída:  dw_o_1={dw_o_1:.4f}, dw_o_2={dw_o_2:.4f}, db_o={db_o:.4f}")
        print(f"  Oculta h1: dw_h1_1={dw_h1_1:.4f}, dw_h1_2={dw_h1_2:.4f}, db_h1={db_h1:.4f}")
        print(f"  Oculta h2: dw_h2_1={dw_h2_1:.4f}, dw_h2_2={dw_h2_2:.4f}, db_h2={db_h2:.4f}")
        
        self.w_o_1 += dw_o_1
        self.w_o_2 += dw_o_2
        self.b_o += db_o
        
        self.w_h1_1 += dw_h1_1
        self.w_h1_2 += dw_h1_2
        self.b_h1 += db_h1
        
        self.w_h2_1 += dw_h2_1
        self.w_h2_2 += dw_h2_2
        self.b_h2 += db_h2
        
        print("\nNovos Pesos e Biases após a atualização:")
        print(f"  w_o_1={self.w_o_1:.4f}, w_o_2={self.w_o_2:.4f}, b_o={self.b_o:.4f}")
        print(f"  w_h1_1={self.w_h1_1:.4f}, w_h1_2={self.w_h1_2:.4f}, b_h1={self.b_h1:.4f}")
        print(f"  w_h2_1={self.w_h2_1:.4f}, w_h2_2={self.w_h2_2:.4f}, b_h2={self.b_h2:.4f}")
        print("-" * 60)

    def train_epoch(self, data):
        squared_errors = []
        for x1, x2, target in data:
            _, a_h1, _, a_h2, _, a_o = self.forward(x1, x2)
            
            delta_o = (target - a_o) * sigmoid_derivative(a_o)
            delta_h1 = sigmoid_derivative(a_h1) * (delta_o * self.w_o_1)
            delta_h2 = sigmoid_derivative(a_h2) * (delta_o * self.w_o_2)
            
            self.w_o_1 += self.eta * delta_o * a_h1
            self.w_o_2 += self.eta * delta_o * a_h2
            self.b_o += self.eta * delta_o
            
            self.w_h1_1 += self.eta * delta_h1 * x1
            self.w_h1_2 += self.eta * delta_h1 * x2
            self.b_h1 += self.eta * delta_h1
            
            self.w_h2_1 += self.eta * delta_h2 * x1
            self.w_h2_2 += self.eta * delta_h2 * x2
            self.b_h2 += self.eta * delta_h2
            
            squared_errors.append(0.5 * (target - a_o) ** 2)
            
        return sum(squared_errors) / len(squared_errors)

def main():
    data = [
        (0, 0, 0),
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 0)
    ]
    
    print("====================================================")
    print("        CLASSIFICADOR REDE MLP - PORTA XOR          ")
    print("====================================================")
    
    mlp_custom = MLP_XOR(eta=0.5, use_custom_weights=True)
    mlp_custom.train_step_verbose(x1=1, x2=0, target=1)
    
    print("\nIniciando o treinamento completo para o XOR (com inicialização de pesos aleatória)...")
    mlp_train = MLP_XOR(eta=0.5, use_custom_weights=False)
    
    print("\nPesos iniciais aleatórios:")
    print(f"  Oculta h1: w_h1_1={mlp_train.w_h1_1:.4f}, w_h1_2={mlp_train.w_h1_2:.4f}, b_h1={mlp_train.b_h1:.4f}")
    print(f"  Oculta h2: w_h2_1={mlp_train.w_h2_1:.4f}, w_h2_2={mlp_train.w_h2_2:.4f}, b_h2={mlp_train.b_h2:.4f}")
    print(f"  Saída:     w_o_1={mlp_train.w_o_1:.4f}, w_o_2={mlp_train.w_o_2:.4f}, b_o={mlp_train.b_o:.4f}")
    
    max_epochs = 50000
    epoch = 0
    
    while epoch < max_epochs:
        epoch += 1
        mse = mlp_train.train_epoch(data)
        
        all_correct = True
        for x1, x2, target in data:
            _, _, _, _, _, a_o = mlp_train.forward(x1, x2)
            pred = 1 if a_o >= 0.5 else 0
            if pred != target:
                all_correct = False
                break
                
        if epoch % 1000 == 0 or (all_correct and mse < 0.01):
            print(f"Época {epoch:5d} | MSE: {mse:.6f} | XOR Resolvido: {all_correct}")
            
        if all_correct and mse < 0.01:
            break
            
    print("\n====================================================")
    print(f"Treinamento Concluído em {epoch} épocas!")
    print(f"MSE Final: {mse:.6f}")
    print("====================================================")
    
    print("\nTestando o Classificador MLP Final para XOR:")
    for x1, x2, target in data:
        _, _, _, _, _, a_o = mlp_train.forward(x1, x2)
        pred = 1 if a_o >= 0.5 else 0
        status = "Correto" if pred == target else "Incorreto"
        print(f"  XOR({x1}, {x2}) -> Esperado: {target} | Saída Real da Rede: {a_o:.4f} -> Predito: {pred} ({status})")

if __name__ == "__main__":
    main()
