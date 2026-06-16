# Redes Neurais

Este repositório contém implementações de modelos de redes neurais artificiais implementados do zero em Python para resolver portas lógicas clássicas. Os scripts servem como ferramenta didática para entender o fluxo de cálculo (forward e backward propagation) de algoritmos fundamentais de aprendizado de máquina.

## Conteúdo do Repositório

### 1. `perceptron_or.py` (Perceptron de Camada Única)
* **Objetivo:** Resolver a porta lógica **OR** (que é linearmente separável).
* **Estrutura:** 
  * Classificador Perceptron simples com taxa de aprendizado ajustável ($\eta$).
  * Exibição passo a passo de cada padrão apresentado (entradas, pesos antes do ajuste, cálculo do potencial de ativação $u$, saída obtida, erro e novos pesos).
  * Exibição da equação da reta de decisão final encontrada.

### 2. `mlp_xor.py` (Multi-Layer Perceptron)
* **Objetivo:** Resolver a porta lógica **XOR** (que **não** é linearmente separável e requer pelo menos uma camada oculta).
* **Estrutura:**
  * Rede MLP com 2 entradas, 1 camada oculta com 2 neurônios (função de ativação Sigmóide) e 1 neurônio de saída.
  * Implementação manual do **Forward Pass** (Propagação Direta) e do **Backward Pass** (Retropropagação / Backpropagation).
  * Modo detalhado (verbose) mostrando os gradientes calculados ($\delta_o$, $\delta_{h1}$, $\delta_{h2}$) e ajustes dos pesos e biases para fins educacionais.
  * Loop de treinamento principal com parada por erro quadrático médio (MSE) ou convergência total dos padrões.

---

## Como Executar os Scripts

Certifique-se de ter o Python 3 instalado no seu sistema. Não são necessárias bibliotecas de terceiros (como numpy ou tensorflow), pois ambos os códigos foram desenvolvidos utilizando apenas a biblioteca padrão do Python (`math` e `random`).

### Executando o Perceptron (Porta OR)
```bash
python3 perceptron_or.py
```

### Executando a MLP (Porta XOR)
```bash
python3 mlp_xor.py
```
