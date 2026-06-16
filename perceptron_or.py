class PerceptronOR:
    def __init__(self, w_initial, eta=0.5):
        self.w = list(w_initial)
        self.eta = eta

    def predict(self, x1, x2):
        u = self.w[0]*1 + self.w[1]*x1 + self.w[2]*x2
        return 1 if u >= 0 else 0

    def train_epoch(self, data, epoch_num, print_steps=True):
        print(f"\n--- Época {epoch_num} ---")
        errors = 0
        for i, (x1, x2, target) in enumerate(data, 1):
            w_current = list(self.w)
            u = self.w[0]*1 + self.w[1]*x1 + self.w[2]*x2
            y_pred = 1 if u >= 0 else 0
            e = target - y_pred
            if e != 0:
                errors += 1
                self.w[0] += self.eta * e * 1
                self.w[1] += self.eta * e * x1
                self.w[2] += self.eta * e * x2
            if print_steps:
                print(f"Padrão {i}: Entrada=({x1}, {x2}) | Alvo={target}")
                print(f"  Pesos antes: w0={w_current[0]:.2f}, w1={w_current[1]:.2f}, w2={w_current[2]:.2f}")
                print(f"  u = {w_current[0]:.2f}*1 + ({w_current[1]:.2f})*{x1} + ({w_current[2]:.2f})*{x2} = {u:.2f}")
                print(f"  Saída obtida (y_hat) = {y_pred} | Erro (e) = {e}")
                if e != 0:
                    print(f"  Ajuste: Δw0={self.eta * e * 1:.2f}, Δw1={self.eta * e * x1:.2f}, Δw2={self.eta * e * x2:.2f}")
                    print(f"  Novos Pesos: w0={self.w[0]:.2f}, w1={self.w[1]:.2f}, w2={self.w[2]:.2f}")
                else:
                    print("  Sem erro. Pesos mantidos.")
                print("-" * 50)
        return errors

def main():
    data = [
        (0, 0, 0),
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 1)
    ]
    w_initial = [0.5, -0.2, -0.1]
    eta = 0.5
    print("====================================================")
    print("           CLASSIFICADOR PERCEPTRON - OR            ")
    print("====================================================")
    print(f"Pesos iniciais: w0(bias)={w_initial[0]}, w1={w_initial[1]}, w2={w_initial[2]}")
    print(f"Taxa de aprendizado (eta): {eta}")
    perceptron = PerceptronOR(w_initial, eta)
    errors = perceptron.train_epoch(data, epoch_num=1, print_steps=True)
    print(f"Total de erros na Época 1: {errors}")
    print(f"Pesos após a Época 1: w0(bias)={perceptron.w[0]:.2f}, w1={perceptron.w[1]:.2f}, w2={perceptron.w[2]:.2f}")
    epoch = 1
    while errors > 0 and epoch < 100:
        epoch += 1
        errors = perceptron.train_epoch(data, epoch_num=epoch, print_steps=False)
        print(f"Época {epoch}: erros = {errors} | Pesos: w0={perceptron.w[0]:.2f}, w1={perceptron.w[1]:.2f}, w2={perceptron.w[2]:.2f}")
    print("\n====================================================")
    print(f"Treinamento concluído com sucesso em {epoch} épocas!")
    print(f"Pesos Finais obtidos: w0(bias)={perceptron.w[0]:.2f}, w1={perceptron.w[1]:.2f}, w2={perceptron.w[2]:.2f}")
    print("====================================================")
    print("\nTestando o Classificador Final:")
    all_correct = True
    for x1, x2, target in data:
        pred = perceptron.predict(x1, x2)
        status = "Correto" if pred == target else "Incorreto"
        print(f"  OR({x1}, {x2}) -> Esperado: {target} | Obtido: {pred} ({status})")
        if pred != target:
            all_correct = False
    if all_correct:
        print("\nO Perceptron resolveu a porta lógica OR com sucesso!")
        w0, w1, w2 = perceptron.w
        print(f"Equação da reta de decisão: {w0:.2f} + ({w1:.2f})*x1 + ({w2:.2f})*x2 = 0")
        if w2 != 0:
            m = -w1 / w2
            c = -w0 / w2
            print(f"Ou seja: x2 = {m:.2f}*x1 + ({c:.2f})")

if __name__ == "__main__":
    main()
