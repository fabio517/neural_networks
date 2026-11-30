# coding: utf-8
# EXERCICIO 2 ORGANIZADO - VS CODE / PYTHON
# Cada # %% corresponde a uma celula do Notebook.

# %% [markdown]
# # Exercício 2 — Aproximação da função *peaks* com PyTorch
#
# **Objetivo:** aproximar uma função de duas variáveis com redes *feed-forward* e comparar o efeito da arquitetura, número de épocas, sementes, profundidade e ativação.
#
# **Como executar:** reinicie o kernel e selecione **Run All**. As células seguem a ordem do experimento. Gráficos, tabelas e pesos são salvos na pasta `Resultados/`.
#
# **Organização:** o código foi mantido simples, com `for`, `nn.Linear`, `Tanh`, `Adam` e comentários em português. Cada experimento tem dados e nomes separados para evitar misturas.
#
# **Atenção:** com apenas 20 pontos de treinamento, MSE de treinamento pequeno não garante bom erro em toda a malha. A época 2000 é um **corte prático de treinamento**, não o melhor ponto comprovado de generalização.

# %% [markdown]
# ## A. Bibliotecas e pastas
#
# Importamos apenas as bibliotecas utilizadas. Todas as saídas ficarão separadas por tipo de arquivo.

# %%
# ============================================================
# EXERCÍCIO 2 - REDE NEURAL FEED FORWARD COM PYTORCH
# ============================================================

# 0. Importação das bibliotecas

import torch
# Redes pequenas em CPU: evita custo de muitas threads
torch.set_num_threads(1)
import torch.nn as nn
import torch.optim as optim

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader, random_split

# ============================================================
# ORGANIZAÇÃO DOS RESULTADOS
# ============================================================

from pathlib import Path

# Pasta onde está localizado o Notebook
PASTA_PROJETO = Path.cwd()  # execute o Notebook na pasta do projeto

# Pasta principal de resultados
PASTA_RESULTADOS = PASTA_PROJETO / "Resultados"

# Criar subpastas
PASTA_FIGURAS = PASTA_RESULTADOS / "Figuras"
PASTA_TABELAS = PASTA_RESULTADOS / "Tabelas"
PASTA_MODELOS = PASTA_RESULTADOS / "Modelos"
PASTA_ANALISES = PASTA_RESULTADOS / "Analises"

for pasta in [
    PASTA_FIGURAS,
    PASTA_TABELAS,
    PASTA_MODELOS,
    PASTA_ANALISES
]:
    pasta.mkdir(parents=True, exist_ok=True)

print("Resultados serão salvos em:")
print(PASTA_RESULTADOS)
print(PASTA_RESULTADOS.resolve())


# Semente para reprodutibilidade
SEED = 0

torch.manual_seed(SEED)
np.random.seed(SEED)

print("PyTorch:", torch.__version__)
print("Semente:", SEED)


# %% [markdown]
# ## B. Função verdadeira e dados
#
# Geramos os 30 pares $(x_1,x_2)$; vinte serão usados no treinamento e dez serão reservados para teste. A função `funcao_peaks` fica disponível também para o Exercício 3, caso precisemos de outra função-alvo.

# %%
# ============================================================
# 1. DEFINIÇÃO DOS DADOS SINTÉTICOS
# ============================================================

# Inputs: x1, x2
# Output: y_true

# Função que gera a saída correta para qualquer par (x1, x2)
def funcao_peaks(x1, x2):
    return (
        3*(1-x1)**2 * torch.exp(-x1**2-(x2+1)**2)
        - 10*(x1/5-x1**3-x2**5)*torch.exp(-x1**2-x2**2)
        - (1/3)*torch.exp(-(x1+1)**2-x2**2)
    )


class FunctionDataset(Dataset):

    def __init__(self, num_samples=30):

        self.num_samples = num_samples

        # Gerar pontos aleatórios no intervalo [-3, 3]
        # Cada linha contém um par (x1, x2)
        self.features = -3 + 6*torch.rand(num_samples, 2)

        # Separar as duas variáveis
        x1 = self.features[:, 0]
        x2 = self.features[:, 1]

        # Calcular os valores exatos da função
        y = funcao_peaks(x1, x2)

        # Saídas verdadeiras: [num_samples, 1]
        self.targets = y.unsqueeze(1)

    # Número de amostras disponíveis
    def __len__(self):

        return self.num_samples

    # Retorna uma amostra: (features, target)
    def __getitem__(self, idx):

        return self.features[idx], self.targets[idx]


# Criar o conjunto completo
NUM_SAMPLES = 30

full_dataset = FunctionDataset(num_samples=NUM_SAMPLES)

print("Número total de amostras:", len(full_dataset))

print("\nDimensões dos tensores:")
print("Features:", full_dataset.features.shape)
print("Targets :", full_dataset.targets.shape)

print("\nPrimeira amostra:")
print(full_dataset[0])


# %% [markdown]
# ## C. Divisão treino/teste
#
# A divisão 20/10 usa a mesma semente em todas as verificações do conjunto original. Não gere novos dados depois para avaliar esta rede.

# %%
# ============================================================
# 2. DIVISÃO DOS DADOS E DATALOADERS
# ============================================================

# Divisão das amostras
TRAIN_SIZE = 20
TEST_SIZE = 10

# Separação aleatória dos conjuntos
train_dataset, test_dataset = random_split(
    full_dataset,
    [TRAIN_SIZE, TEST_SIZE],
    generator=torch.Generator().manual_seed(SEED)
)

print("Amostras de treinamento:", len(train_dataset))
print("Amostras de teste:", len(test_dataset))


# Criar DataLoaders
BATCH_SIZE = 5

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=TEST_SIZE,
    shuffle=False
)

print("\nBatches de treinamento:", len(train_loader))
print("Batches de teste:", len(test_loader))


# Verificar um batch
features, targets = next(iter(train_loader))

print("\nDimensões do primeiro batch:")
print("Features:", features.shape)
print("Targets :", targets.shape)


# %% [markdown]
# **Verificação dos dados:** na primeira execução, guardamos a referência; nas próximas, comparamos antes de sobrescrever qualquer coisa.

# %%
# Verificar se os mesmos 30 pontos foram reproduzidos
arquivo_dados = PASTA_TABELAS / "dados_referencia.pt"

dados_atuais = {
    "features": full_dataset.features,
    "targets": full_dataset.targets,
    "train_indices": train_dataset.indices,
    "test_indices": test_dataset.indices
}

if arquivo_dados.exists():
    referencia = torch.load(arquivo_dados, map_location="cpu", weights_only=True)
    assert torch.equal(dados_atuais["features"], referencia["features"])
    assert torch.equal(dados_atuais["targets"], referencia["targets"])
    assert dados_atuais["train_indices"] == referencia["train_indices"]
    assert dados_atuais["test_indices"] == referencia["test_indices"]
    print("Dados iguais à referência anterior: OK")
else:
    torch.save(dados_atuais, arquivo_dados)
    print("Primeira execução: referência dos dados salva.")


# %% [markdown]
# ## D. Rede inicial 64×64
#
# Começamos com a rede original, sem alterar sua classe: duas camadas ocultas, Tanh e saída linear. Mantemos esta estrutura para carregar os pesos `.pth` existentes.

# %%
# ============================================================
# 3. DEFINIÇÃO DA REDE NEURAL
# ============================================================

class FunctionPredictor(nn.Module):

    def __init__(self, input_size, hidden_size1,
                 hidden_size2, output_size):

        super().__init__()

        # Camadas totalmente conectadas
        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.fc3 = nn.Linear(hidden_size2, output_size)

        # Função de ativação
        self.func = nn.Tanh()

    def forward(self, x):

        # Primeira camada oculta
        out = self.fc1(x)       # z1 = W1*x + b1
        out = self.func(out)    # a1 = tanh(z1)

        # Segunda camada oculta
        out = self.fc2(out)     # z2 = W2*a1 + b2
        out = self.func(out)    # a2 = tanh(z2)

        # Camada de saída
        out = self.fc3(out)     # y_pred = W3*a2 + b3

        return out


# Arquitetura da rede
INPUT_SIZE = 2
HIDDEN_SIZE1 = 64
HIDDEN_SIZE2 = 64
OUTPUT_SIZE = 1

# Criar o modelo
model = FunctionPredictor(
    INPUT_SIZE,
    HIDDEN_SIZE1,
    HIDDEN_SIZE2,
    OUTPUT_SIZE
)

print("Arquitetura da rede neural:")
print(model)


# Número de parâmetros treináveis
NUM_PARAMETERS = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("\nParâmetros treináveis:", NUM_PARAMETERS)


# %% [markdown]
# ## E. Treinamento da rede inicial
#
# O treinamento usa Adam e MSE. Cada época atualiza os pesos com os quatro lotes de cinco observações; depois avaliamos os 20 pontos de treino e os 10 pontos de teste.

# %%
# ============================================================
# 4. ALGORITMO DE TREINAMENTO
# ============================================================

# Hiperparâmetros
LEARNING_RATE = 0.001
NUM_EPOCHS = 5000

# Função de custo: Mean Squared Error
criterion = nn.MSELoss()

# Otimizador Adam
optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Histórico das perdas
train_loss_vec = []
test_loss_vec = []


# ============================================================
# LOOP DE TREINAMENTO
# ============================================================

for epoch in range(NUM_EPOCHS):

    # --------------------------------------------------------
    # 1. TREINAMENTO
    # --------------------------------------------------------

    model.train()

    for features, y_true in train_loader:

        # Forward propagation
        y_pred = model(features)

        # Calcular a função de custo
        loss = criterion(y_pred, y_true)

        # Zerar os gradientes anteriores
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Atualizar pesos e biases
        optimizer.step()


    # --------------------------------------------------------
    # 2. AVALIAÇÃO AO FINAL DA ÉPOCA
    # --------------------------------------------------------

    model.eval()

    train_loss_sum = 0.0
    test_loss_sum = 0.0

    with torch.no_grad():

        # Avaliação dos dados de treinamento
        for features, y_true in train_loader:

            y_pred = model(features)

            loss = criterion(y_pred, y_true)

            train_loss_sum += loss.item()*len(features)

        # Avaliação dos dados de teste
        for features, y_true in test_loader:

            y_pred = model(features)

            loss = criterion(y_pred, y_true)

            test_loss_sum += loss.item()*len(features)


    # --------------------------------------------------------
    # 3. ARMAZENAR OS RESULTADOS
    # --------------------------------------------------------

    train_mse = train_loss_sum/TRAIN_SIZE
    test_mse = test_loss_sum/TEST_SIZE

    train_loss_vec.append(train_mse)
    test_loss_vec.append(test_mse)


    # Mostrar resultados a cada 1000 épocas
    if (epoch + 1) % 1000 == 0:

        print(
            f"Epoch [{epoch+1}/{NUM_EPOCHS}] | "
            f"Train MSE: {train_mse:.6f} | "
            f"Test MSE: {test_mse:.6f}"
        )


print("\nTreinamento concluído!")


# %% [markdown]
# ## F. Evolução do MSE
#
# O histórico é avaliado a cada época. A escala logarítmica permite visualizar erros de magnitudes diferentes. **MSE de treino baixo não significa que a função inteira esteja correta.**

# %%
# ============================================================
# 5. PÓS-PROCESSAMENTO: EVOLUÇÃO DA LOSS
# ============================================================

plt.figure(figsize=(9, 5))

# Evolução da loss de treinamento
plt.plot(
    range(1, NUM_EPOCHS + 1),
    train_loss_vec,
    label="Training data"
)

# Evolução da loss de teste
plt.plot(
    range(1, NUM_EPOCHS + 1),
    test_loss_vec,
    label="Test data"
)

# Escala logarítmica
plt.xscale("log")
plt.yscale("log")

plt.xlabel("Epochs")
plt.ylabel("MSE Loss")
plt.title("Evolução da função de custo")

plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()


# Salvar a figura em PNG
plt.savefig(
    PASTA_FIGURAS / "loss_64x64.png",
    dpi=300,
    bbox_inches="tight"
)

# Salvar a figura em PDF
plt.savefig(
    PASTA_FIGURAS / "loss_64x64.pdf",
    bbox_inches="tight"
)

plt.show()


# Resultados finais
print(f"Train MSE: {train_loss_vec[-1]:.6f}")
print(f"Test MSE : {test_loss_vec[-1]:.6f}")

print(f"Train RMSE: {np.sqrt(train_loss_vec[-1]):.6f}")
print(f"Test RMSE : {np.sqrt(test_loss_vec[-1]):.6f}")


# %% [markdown]
# ## G. Superfícies da função verdadeira e da rede 64×64
#
# A malha de 100×100 pontos é usada apenas para visualizar/avaliar a função conhecida; a rede não recebe estes 10 000 pontos no treinamento.

# %%
# ============================================================
# 6. PÓS-PROCESSAMENTO: SUPERFÍCIES 3D
# ============================================================

# Criar uma malha no intervalo [-3, 3]
GRID_SIZE = 100

x1 = torch.linspace(-3, 3, GRID_SIZE)
x2 = torch.linspace(-3, 3, GRID_SIZE)

X1, X2 = torch.meshgrid(x1, x2, indexing="ij")


# Transformar a malha em pares (x1, x2)
features_grid = torch.stack(
    [X1.reshape(-1), X2.reshape(-1)],
    dim=1
)

X_grid = features_grid


# ============================================================
# FUNÇÃO VERDADEIRA
# ============================================================

a = features_grid[:, 0]
b = features_grid[:, 1]

y_true_grid = funcao_peaks(a, b)
Y_grid = y_true_grid.unsqueeze(1)


# ============================================================
# PREVISÃO DA REDE NEURAL
# ============================================================

model.eval()

with torch.no_grad():
    y_pred_grid = model(features_grid)


# Transformar os resultados em matrizes
Y_true = y_true_grid.reshape(GRID_SIZE, GRID_SIZE).numpy()
Y_pred = y_pred_grid.reshape(GRID_SIZE, GRID_SIZE).numpy()


# ============================================================
# RECUPERAR OS PONTOS DE TREINAMENTO E TESTE
# ============================================================

X_train_plot = full_dataset.features[train_dataset.indices].numpy()
Y_train_plot = full_dataset.targets[train_dataset.indices].numpy()

X_test_plot = full_dataset.features[test_dataset.indices].numpy()
Y_test_plot = full_dataset.targets[test_dataset.indices].numpy()


# ============================================================
# CRIAR AS SUPERFÍCIES
# ============================================================

fig = plt.figure(figsize=(14, 6))

ax1 = fig.add_subplot(121, projection="3d")
ax2 = fig.add_subplot(122, projection="3d")

# Escala comum de cores e alturas
vmin = min(Y_true.min(), Y_pred.min())
vmax = max(Y_true.max(), Y_pred.max())


# ------------------------------------------------------------
# FUNÇÃO ORIGINAL
# ------------------------------------------------------------

ax1.plot_surface(
    X1.numpy(), X2.numpy(), Y_true,
    cmap="viridis",
    vmin=vmin,
    vmax=vmax,
    alpha=0.85
)

ax1.scatter(
    X_train_plot[:, 0], X_train_plot[:, 1], Y_train_plot[:, 0],
    color="red", s=35, label="Training data"
)

ax1.scatter(
    X_test_plot[:, 0], X_test_plot[:, 1], Y_test_plot[:, 0],
    color="black", s=30, label="Test data"
)

ax1.set_title("Função original")
ax1.set_xlabel("x1")
ax1.set_ylabel("x2")
ax1.set_zlabel("y_true")
ax1.set_zlim(vmin, vmax)
ax1.legend()


# ------------------------------------------------------------
# FUNÇÃO APROXIMADA PELA REDE
# ------------------------------------------------------------

ax2.plot_surface(
    X1.numpy(), X2.numpy(), Y_pred,
    cmap="viridis",
    vmin=vmin,
    vmax=vmax,
    alpha=0.85
)

ax2.scatter(
    X_train_plot[:, 0], X_train_plot[:, 1], Y_train_plot[:, 0],
    color="red", s=35, label="Training data"
)

ax2.scatter(
    X_test_plot[:, 0], X_test_plot[:, 1], Y_test_plot[:, 0],
    color="black", s=30, label="Test data"
)

ax2.set_title("Função aproximada pela rede neural")
ax2.set_xlabel("x1")
ax2.set_ylabel("x2")
ax2.set_zlabel("y_pred")
ax2.set_zlim(vmin, vmax)
ax2.legend()

plt.tight_layout()

# Salvar as superfícies tridimensionais
fig.savefig(
    PASTA_FIGURAS / "superficies_64x64.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    PASTA_FIGURAS / "superficies_64x64.pdf",
    bbox_inches="tight"
)

plt.show()


# %% [markdown]
# ## H. Avaliação, gráficos e arquivos da rede inicial
#
# Dividimos o pós-processamento em blocos menores: métricas, gráfico real × previsto, erro espacial, tabela e função verdadeira.

# %%
# ============================================================
# 7. PÓS-PROCESSAMENTO: AVALIAÇÃO DOS RESULTADOS
# ============================================================

# Recuperar os tensores de teste
X_test_tensor = full_dataset.features[test_dataset.indices]
Y_test_tensor = full_dataset.targets[test_dataset.indices]

# Previsões com a rede treinada
model.eval()

with torch.no_grad():
    Y_test_pred = model(X_test_tensor)


# ============================================================
# TABELA COMPARATIVA
# ============================================================

resultados = pd.DataFrame({

    "x1": X_test_tensor[:, 0].numpy(),
    "x2": X_test_tensor[:, 1].numpy(),

    "y_true": Y_test_tensor[:, 0].numpy(),
    "y_pred": Y_test_pred[:, 0].numpy()

})

# Calcular os erros
resultados["Erro"] = resultados["y_pred"] - resultados["y_true"]
resultados["Erro absoluto"] = abs(resultados["Erro"])

print("Resultados dos 10 pontos de teste:")
display(resultados.round(4))


# ============================================================
# MÉTRICAS DE DESEMPENHO
# ============================================================

MSE_test = criterion(Y_test_pred, Y_test_tensor).item()
RMSE_test = np.sqrt(MSE_test)

MAE_test = resultados["Erro absoluto"].mean()

# Avaliação da superfície completa na malha
Erro_grid = Y_pred - Y_true

MSE_grid = np.mean(Erro_grid**2)
RMSE_grid = np.sqrt(MSE_grid)
MAE_grid = np.mean(np.abs(Erro_grid))
MAX_error_grid = np.max(np.abs(Erro_grid))

print("\nMÉTRICAS DE DESEMPENHO")
print("--------------------------------")
print(f"Train MSE     : {train_loss_vec[-1]:.6f}")
print(f"Test MSE      : {MSE_test:.6f}")
print(f"Test RMSE     : {RMSE_test:.6f}")
print(f"Test MAE      : {MAE_test:.6f}")
print("--------------------------------")
print(f"Grid MSE      : {MSE_grid:.6f}")
print(f"Grid RMSE     : {RMSE_grid:.6f}")
print(f"Grid MAE      : {MAE_grid:.6f}")
print(f"Grid Max Error: {MAX_error_grid:.6f}")


# %% [markdown]
# **Gráfico: valores verdadeiros × previsões nos dez pontos de teste.** Uma previsão perfeita fica sobre a reta pontilhada.

# %%
# GRÁFICO: VALORES REAIS VS. PREVISTOS

# ============================================================

plt.figure(figsize=(6, 6))

plt.scatter(
    resultados["y_true"],
    resultados["y_pred"],
    s=60,
    label="Test data"
)

# Linha ideal: y_pred = y_true
valor_min = min(
    resultados["y_true"].min(),
    resultados["y_pred"].min()
)

valor_max = max(
    resultados["y_true"].max(),
    resultados["y_pred"].max()
)

plt.plot(
    [valor_min, valor_max],
    [valor_min, valor_max],
    "--",
    label="Previsão ideal"
)

plt.xlabel("y_true")
plt.ylabel("y_pred")
plt.title("Comparação entre valores reais e previstos")

plt.axis("equal")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(PASTA_FIGURAS / "real_vs_predito_64x64.png", dpi=300, bbox_inches="tight")
plt.savefig(PASTA_FIGURAS / "real_vs_predito_64x64.pdf", bbox_inches="tight")
plt.show()


# %% [markdown]
# **Mapa de erro absoluto:** cores claras mostram onde a diferença entre a função e a rede é maior.

# %%
# MAPA DO ERRO ABSOLUTO

# ============================================================

plt.figure(figsize=(8, 6))

plt.contourf(
    X1.numpy(),
    X2.numpy(),
    np.abs(Erro_grid),
    levels=30,
    cmap="viridis"
)

plt.colorbar(label="Erro absoluto")

# Pontos utilizados no treinamento
plt.scatter(
    X_train_plot[:, 0],
    X_train_plot[:, 1],
    color="red",
    s=30,
    label="Training data"
)

plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Distribuição espacial do erro absoluto")

plt.grid(alpha=0.2)
plt.legend()
plt.tight_layout()


plt.savefig(PASTA_FIGURAS / "erro_absoluto_64x64.png", dpi=300, bbox_inches="tight")
plt.savefig(PASTA_FIGURAS / "erro_absoluto_64x64.pdf", bbox_inches="tight")
plt.show()


# %%
# SALVAR AS TABELAS

# ============================================================

# Salvar os resultados dos 10 pontos de teste
resultados.to_csv(
    PASTA_TABELAS / "resultados_teste_64x64.csv",
    index=False
)

# Salvar em Excel
resultados.to_excel(
    PASTA_TABELAS / "resultados_teste_64x64.xlsx",
    index=False
)

print("Tabelas salvas com sucesso!")

# Histórico das perdas por época

historico = pd.DataFrame({
    "Epoch": range(1, NUM_EPOCHS + 1),
    "Train_MSE": train_loss_vec,
    "Test_MSE": test_loss_vec
})

historico.to_csv(
    PASTA_TABELAS / "historico_loss_64x64.csv",
    index=False
)


# %%
# FUNÇÃO VERDADEIRA + PONTOS DE TREINAMENTO

# ============================================================

plt.figure(figsize=(8, 6))

cont = plt.contourf(
    X1.numpy(), X2.numpy(), Y_true,
    levels=30, cmap="viridis"
)

plt.colorbar(cont, label=r"$y_{true}(x_1,x_2)$")

plt.scatter(
    X_train_plot[:, 0], X_train_plot[:, 1],
    color="red", s=50, label="Training data"
)

plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Função peaks: valores verdadeiros em [-3,3]²")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(PASTA_FIGURAS / "funcao_verdadeira_com_dados.png", dpi=300, bbox_inches="tight")
plt.savefig(PASTA_FIGURAS / "funcao_verdadeira_com_dados.pdf", bbox_inches="tight")
plt.show()


# %% [markdown]
# **Resumo da rede inicial:** a tabela e o arquivo de análise registram os hiperparâmetros e os erros obtidos.

# %%
# ============================================================
# RESUMO DO EXPERIMENTO
# ============================================================

resumo = pd.DataFrame([{

    "Modelo": "Tanh_64x64",

    "Seed": SEED,

    "Treino": TRAIN_SIZE,
    "Teste": TEST_SIZE,

    "Hidden_1": HIDDEN_SIZE1,
    "Hidden_2": HIDDEN_SIZE2,

    "Activation": "Tanh",
    "Optimizer": "Adam",

    "Batch_size": BATCH_SIZE,
    "Learning_rate": LEARNING_RATE,
    "Epochs": NUM_EPOCHS,

    "Train_MSE": train_loss_vec[-1],
    "Test_MSE": MSE_test,
    "Test_RMSE": RMSE_test,
    "Grid_RMSE": RMSE_grid

}])

resumo.to_csv(
    PASTA_TABELAS / "resumo_64x64.csv",
    index=False
)

display(resumo)


# %%
# ============================================================
# REGISTRO DA ANÁLISE CRÍTICA
# ============================================================

analise = f"""
EXPERIMENTO: Tanh_64x64

CONFIGURAÇÃO
Treinamento: {TRAIN_SIZE} amostras
Teste: {TEST_SIZE} amostras
Arquitetura: 2-64-64-1
Épocas: {NUM_EPOCHS}
Learning rate: {LEARNING_RATE}
Batch size: {BATCH_SIZE}

RESULTADOS
Train MSE: {train_loss_vec[-1]:.6f}
Test MSE: {MSE_test:.6f}
Test RMSE: {RMSE_test:.6f}
Grid RMSE: {RMSE_grid:.6f}

ANÁLISE CRÍTICA
O baixo erro de treinamento, associado a um erro maior
no conjunto de teste, sugere possível sobreajuste.

PRÓXIMA ETAPA
Comparar arquiteturas com diferentes números de neurônios.
"""

with open(
    PASTA_ANALISES / "analise_64x64.txt",
    "w",
    encoding="utf-8"
) as arquivo:
    arquivo.write(analise)

print("Análise salva com sucesso!")


# %%
# ============================================================
# SALVAR O MODELO TREINADO
# ============================================================

torch.save(
    model.state_dict(),
    PASTA_MODELOS / "modelo_64x64.pth"
)

print("Modelo salvo com sucesso!")


# %% [markdown]
# ## I. Comparação do número de neurônios
#
# Treinamos redes com 16, 32, 64 e 128 neurônios em cada camada oculta. Cada rede usa os mesmos vinte pontos e uma inicialização reproduzível. O histórico completo é salvo uma única vez.

# %%
# ============================================================
# 8. ANÁLISE DA LARGURA DA REDE NEURAL  (Utilizando los datos del modelo original, sin introducir nuevas muestras aleatorias)
# ============================================================

# Arquiteturas que serão comparadas
ARQUITETURAS = [16, 32, 64, 128]

# Resultados e históricos
resultados_arquiteturas = []
historicos_arquiteturas = {}

# Mesmo conjunto original: manter nomes separados dos experimentos por semente
X_train_base = full_dataset.features[train_dataset.indices]
Y_train_base = full_dataset.targets[train_dataset.indices]
X_test_base = full_dataset.features[test_dataset.indices]
Y_test_base = full_dataset.targets[test_dataset.indices]

# A malha X_grid / Y_grid já foi definida na seção G.
EPOCAS_AVALIACAO = [20, 50, 100, 250, 500, 1000, 2000, 5000]
resultados_epocas_grid = []

print("Arquiteturas:", ARQUITETURAS)
print("Treinamento:", X_train_base.shape)
print("Teste:", X_test_base.shape)
print("Malha:", X_grid.shape)


# %%
# ============================================================
# 9. TREINAMENTO DAS DIFERENTES ARQUITETURAS
# ============================================================

for hidden_size in ARQUITETURAS:  # Cada rede começa com novos pesos

    # Identificação do experimento
    nome = f"Tanh_{hidden_size}x{hidden_size}_seed{SEED}"

    print(f"\nTreinando modelo: {nome}")

    # Mesma semente para cada arquitetura
    torch.manual_seed(SEED)

    # Criar uma nova rede
    modelo_atual = FunctionPredictor(
        INPUT_SIZE,
        hidden_size,
        hidden_size,
        OUTPUT_SIZE
    )

    # Otimizador e função de custo
    criterio = nn.MSELoss()

    otimizador = optim.Adam(
        modelo_atual.parameters(),
        lr=LEARNING_RATE
    )

    # DataLoader com mesma sequência aleatória
    gerador = torch.Generator().manual_seed(SEED + 100)

    loader_atual = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=gerador
    )

    train_loss = []
    test_loss = []

    # --------------------------------------------------------
    # TREINAMENTO
    # --------------------------------------------------------

    for epoch in range(NUM_EPOCHS):

        modelo_atual.train() 

        for features, y_true in loader_atual:

            # Forward
            y_pred = modelo_atual(features)

            # Loss
            loss = criterio(y_pred, y_true)

            # Backpropagation
            otimizador.zero_grad()
            loss.backward()
            otimizador.step()

        # Avaliação ao final de cada época
        modelo_atual.eval()

        with torch.no_grad():

            y_train_pred = modelo_atual(X_train_base)
            y_test_pred = modelo_atual(X_test_base)

            mse_train = criterio(y_train_pred, Y_train_base).item()
            mse_test = criterio(y_test_pred, Y_test_base).item()

        train_loss.append(mse_train)
        test_loss.append(mse_test)

        # Para a rede 32x32: guardar o erro da malha e os pesos
        # somente nas épocas de interesse (sem outro treinamento).
        if hidden_size == 32 and (epoch + 1) in EPOCAS_AVALIACAO:
            with torch.no_grad():
                pred_grid_epoca = modelo_atual(X_grid)
                mse_grid_epoca = criterio(pred_grid_epoca, Y_grid).item()

            resultados_epocas_grid.append({
                "Epoch": epoch + 1,
                "Train_RMSE": np.sqrt(mse_train),
                "Test_RMSE": np.sqrt(mse_test),
                "Grid_RMSE": np.sqrt(mse_grid_epoca)
            })

            torch.save(
                modelo_atual.state_dict(),
                PASTA_MODELOS / f"modelo_Tanh_32x32_seed{SEED}_epoch{epoch+1}.pth"
            )

    # --------------------------------------------------------
    # AVALIAÇÃO FINAL
    # --------------------------------------------------------

    modelo_atual.eval()

    with torch.no_grad():

        Y_grid_pred = modelo_atual(X_grid)

        mse_grid = criterio(Y_grid_pred, Y_grid).item()

    # Número de parâmetros
    parametros = sum(
        p.numel() for p in modelo_atual.parameters()
    )

    # Guardar os resultados
    resultados_arquiteturas.append({

        "Modelo": nome,
        "Neuronios": hidden_size,
        "Parametros": parametros,
        "Train_MSE": train_loss[-1],
        "Test_MSE": test_loss[-1],
        "Test_RMSE": np.sqrt(test_loss[-1]),
        "Grid_RMSE": np.sqrt(mse_grid)

    })

    # Guardar histórico
    historicos_arquiteturas[nome] = {
        "train": train_loss,
        "test": test_loss
    }

    # Salvar os pesos treinados
    torch.save(
        modelo_atual.state_dict(),
        PASTA_MODELOS / f"modelo_{nome}.pth"
    )

    # Salvar o histórico da loss
    pd.DataFrame({

        "Epoch": range(1, NUM_EPOCHS + 1),
        "Train_MSE": train_loss,
        "Test_MSE": test_loss

    }).to_csv(
        PASTA_TABELAS / f"historico_{nome}.csv",
        index=False
    )

    print(
        f"Parâmetros: {parametros} | "
        f"Train MSE: {train_loss[-1]:.6f} | "
        f"Test RMSE: {np.sqrt(test_loss[-1]):.6f} | "
        f"Grid RMSE: {np.sqrt(mse_grid):.6f}"
    )

print("\nTodos os treinamentos foram concluídos!")


# %%
# ============================================================
# 10. COMPARAÇÃO DOS RESULTADOS
# ============================================================

tabela_arquiteturas = pd.DataFrame(resultados_arquiteturas)

# Ordenar por número de neurônios
tabela_arquiteturas = tabela_arquiteturas.sort_values(
    "Neuronios"
)

display(tabela_arquiteturas.round(6))

# Salvar os resultados
tabela_arquiteturas.to_csv(
    PASTA_TABELAS / "comparacao_arquiteturas.csv",
    index=False
)

tabela_arquiteturas.to_excel(
    PASTA_TABELAS / "comparacao_arquiteturas.xlsx",
    index=False
)

print("Comparação salva com sucesso!")


# %%
# ============================================================
# 11. GRÁFICO COMPARATIVO DAS ARQUITETURAS
# ============================================================

plt.figure(figsize=(9, 5))

plt.plot(
    tabela_arquiteturas["Neuronios"],
    tabela_arquiteturas["Test_RMSE"],
    marker="o",
    label="Test RMSE"
)

plt.plot(
    tabela_arquiteturas["Neuronios"],
    tabela_arquiteturas["Grid_RMSE"],
    marker="s",
    label="Grid RMSE"
)

plt.xlabel("Neurônios por camada oculta")
plt.ylabel("RMSE")
plt.title("Influência da largura da rede neural")

plt.xticks(ARQUITETURAS)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

# Salvar a figura
plt.savefig(
    PASTA_FIGURAS / "comparacao_largura.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    PASTA_FIGURAS / "comparacao_largura.pdf",
    bbox_inches="tight"
)

plt.show()


# %% [markdown]
# ## J. Épocas e erros da rede 32×32
#
# Os arquivos de histórico das arquiteturas contêm o MSE em todas as 5000 épocas. Para a rede 32×32, também registramos o RMSE da malha em oito épocas de interesse. **Não é necessário treinar esta rede novamente.**

# %%
# ============================================================
# 12. ANÁLISE DA INFLUÊNCIA DO NÚMERO DE ÉPOCAS
# ============================================================

# Épocas que serão analisadas
EPOCAS_ANALISE = [250, 500, 1000, 2000, 3000, 5000]

resultados_epocas = []

# Ler os históricos já armazenados
for neuronios in [16, 32, 64, 128]:

    nome = f"Tanh_{neuronios}x{neuronios}_seed{SEED}"

    historico = pd.read_csv(
        PASTA_TABELAS / f"historico_{nome}.csv"
    )

    for epoca in EPOCAS_ANALISE:

        # Selecionar a época correspondente
        linha = historico.loc[
            historico["Epoch"] == epoca
        ].iloc[0]

        resultados_epocas.append({

            "Neuronios": neuronios,
            "Epochs": epoca,

            "Train_RMSE": np.sqrt(linha["Train_MSE"]),
            "Test_RMSE": np.sqrt(linha["Test_MSE"])

        })


# Criar tabela
tabela_epocas = pd.DataFrame(resultados_epocas)

display(tabela_epocas.round(6))

# Salvar tabela
tabela_epocas.to_csv(
    PASTA_TABELAS / "comparacao_epocas.csv",
    index=False
)


# %%
# ============================================================
# 13. GRÁFICO COMPARATIVO DAS ÉPOCAS
# ============================================================

plt.figure(figsize=(9, 5))

for neuronios in [16, 32, 64, 128]:

    dados = tabela_epocas[
        tabela_epocas["Neuronios"] == neuronios
    ]

    plt.plot(
        dados["Epochs"],
        dados["Test_RMSE"],
        marker="o",
        label=f"{neuronios} neurônios"
    )

plt.xlabel("Épocas")
plt.ylabel("Test RMSE")

plt.title("Influência do número de épocas")
plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()

plt.savefig(
    PASTA_FIGURAS / "comparacao_epocas.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    PASTA_FIGURAS / "comparacao_epocas.pdf",
    bbox_inches="tight"
)

plt.show()


# %% [markdown]
# **Nota metodológica:** o mínimo do conjunto de teste é mostrado apenas como análise exploratória. Usar os mesmos dez pontos para selecionar o modelo e avaliar seu desempenho produz viés otimista.

# %%
# ============================================================
# 14. IDENTIFICAR A ÉPOCA DE MENOR ERRO
# ============================================================

melhores_epocas = []

for neuronios in [16, 32, 64, 128]:

    nome = f"Tanh_{neuronios}x{neuronios}_seed{SEED}"

    historico = pd.read_csv(
        PASTA_TABELAS / f"historico_{nome}.csv"
    )

    # Encontrar o menor MSE registrado
    indice = historico["Test_MSE"].idxmin()

    melhor_epoca = historico.loc[indice, "Epoch"]
    melhor_mse = historico.loc[indice, "Test_MSE"]

    melhores_epocas.append({

        "Neuronios": neuronios,
        "Melhor_epoca": int(melhor_epoca),
        "Menor_Test_RMSE": np.sqrt(melhor_mse),
        "RMSE_5000": np.sqrt(
            historico["Test_MSE"].iloc[-1]
        )

    })


tabela_melhores = pd.DataFrame(melhores_epocas)

display(tabela_melhores.round(6))


# %%
# Resultados obtidos DURANTE a comparação das arquiteturas
# (sem repetir 5000 épocas de treinamento)
tabela_grid_epocas = pd.DataFrame(resultados_epocas_grid)
tabela_grid_epocas = tabela_grid_epocas.sort_values("Epoch")

display(tabela_grid_epocas.round(6))

tabela_grid_epocas.to_csv(
    PASTA_TABELAS / "comparacao_grid_epocas_32x32_corrigida.csv",
    index=False
)
print("Resultados da rede 32x32 salvos sem treinamento duplicado.")


# %%
# ============================================================
# 16. COMPARAÇÃO DOS ERROS POR ÉPOCA - VERIFICADA
# ============================================================

# Recuperar os resultados originais salvos
tabela_grafico = pd.read_csv(
    PASTA_TABELAS / "comparacao_grid_epocas_32x32_corrigida.csv"
)

# Verificar os valores antes de gerar a figura
display(tabela_grafico.round(6))

# Criar o gráfico
plt.figure(figsize=(9, 5))

plt.plot(
    tabela_grafico["Epoch"],
    tabela_grafico["Train_RMSE"],
    marker="o",
    linewidth=2,
    label="Train RMSE"
)

plt.plot(
    tabela_grafico["Epoch"],
    tabela_grafico["Test_RMSE"],
    marker="s",
    linewidth=2,
    label="Test RMSE"
)

plt.plot(
    tabela_grafico["Epoch"],
    tabela_grafico["Grid_RMSE"],
    marker="^",
    linewidth=2,
    label="Grid RMSE"
)

# Escalas logarítmicas
plt.xscale("log")
plt.yscale("log")

# Épocas avaliadas
plt.xticks(
    tabela_grafico["Epoch"],
    tabela_grafico["Epoch"].astype(str),
    rotation=45
)

plt.xlabel("Épocas (escala logarítmica)")
plt.ylabel("RMSE (escala logarítmica)")

plt.title("Influência das épocas - Rede 32x32")

plt.grid(True, which="both", linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()

# Salvar a figura
plt.savefig(
    PASTA_FIGURAS / "comparacao_grid_epocas_32x32_log_corrigido.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    PASTA_FIGURAS / "comparacao_grid_epocas_32x32_log_corrigido.pdf",
    bbox_inches="tight"
)
plt.show()


# %% [markdown]
# ## K. Influência das sementes
#
# Mudamos a semente para analisar a variabilidade do treinamento. Neste estudo, cada semente muda tanto a amostra quanto a inicialização; por isso a comparação não isola apenas o efeito dos pesos iniciais.

# %%
# ============================================================
# 17. ANÁLISE DE SENSIBILIDADE ÀS SEMENTES_TESTADAS ALEATÓRIAS
# ============================================================

SEMENTES_TESTADAS = [0, 1, 2, 3, 4]
EPOCAS_SEMENTES = [100, 250, 500, 1000, 2000, 3000]

resultados_sementes = []

# Usar a malha X_grid e Y_grid definida na seção G.


# ============================================================
# TREINAMENTO PARA CADA SEMENTE
# ============================================================

for seed in SEMENTES_TESTADAS:

    print(f"\nTreinamento com semente {seed}")

    torch.manual_seed(seed)

    # Gerar 30 novos pontos
    dataset = FunctionDataset(num_samples=30)

    # Dividir em 20 pontos de treino e 10 de teste
    train_data, test_data = random_split(
        dataset,
        [20, 10],
        generator=torch.Generator().manual_seed(seed)
    )

    # DataLoader
    train_loader_seed = DataLoader(
        train_data,
        batch_size=5,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + 100)
    )

    # Tensores para avaliação
    X_train_seed = dataset.features[train_data.indices]
    Y_train_seed = dataset.targets[train_data.indices]

    X_test_seed = dataset.features[test_data.indices]
    Y_test_seed = dataset.targets[test_data.indices]

    # Criar uma nova rede
    model_seed = FunctionPredictor(2, 32, 32, 1)

    criterion_seed = nn.MSELoss()

    optimizer_seed = optim.Adam(
        model_seed.parameters(),
        lr=0.001
    )

    # Treinamento até 3000 épocas
    for epoch in range(1, 3001):

        model_seed.train()

        for features, y_true in train_loader_seed:

            y_pred = model_seed(features)

            loss = criterion_seed(y_pred, y_true)

            optimizer_seed.zero_grad()
            loss.backward()
            optimizer_seed.step()

        # Avaliar nas épocas selecionadas
        if epoch in EPOCAS_SEMENTES:

            model_seed.eval()

            with torch.no_grad():

                pred_train = model_seed(X_train_seed)
                pred_test = model_seed(X_test_seed)
                pred_grid = model_seed(X_grid)

                train_rmse = torch.sqrt(
                    criterion_seed(pred_train, Y_train_seed)
                ).item()

                test_rmse = torch.sqrt(
                    criterion_seed(pred_test, Y_test_seed)
                ).item()

                grid_rmse = torch.sqrt(
                    criterion_seed(pred_grid, Y_grid)
                ).item()

            # Guardar os resultados
            resultados_sementes.append({

                "Seed": seed,
                "Epoch": epoch,
                "Train_RMSE": train_rmse,
                "Test_RMSE": test_rmse,
                "Grid_RMSE": grid_rmse

            })

            # Salvar o modelo
            torch.save(
                model_seed.state_dict(),
                PASTA_MODELOS /
                f"modelo_seed{seed}_epoch{epoch}.pth"
            )


# ============================================================
# TABELA FINAL
# ============================================================

tabela_sementes = pd.DataFrame(resultados_sementes)

display(tabela_sementes.round(5))

tabela_sementes.to_csv(
    PASTA_TABELAS / "comparacao_sementes_3000.csv",
    index=False
)

print("\nExperimento concluído!")


# %%
# ============================================================
# 18. MÉDIA E DESVIO PADRÃO DOS RESULTADOS
# ============================================================

resumo_sementes = tabela_sementes.groupby("Epoch").agg(

    Train_RMSE_medio=("Train_RMSE", "mean"),

    Test_RMSE_medio=("Test_RMSE", "mean"),
    Test_RMSE_desvio=("Test_RMSE", "std"),

    Grid_RMSE_medio=("Grid_RMSE", "mean"),
    Grid_RMSE_desvio=("Grid_RMSE", "std")

).reset_index()

display(resumo_sementes.round(5))

resumo_sementes.to_csv(
    PASTA_TABELAS / "resumo_sementes_3000.csv",
    index=False
)


# %%
# ============================================================
# 19. COMPARAÇÃO ENTRE SEMENTES
# ============================================================

plt.figure(figsize=(9, 5))

plt.errorbar(
    resumo_sementes["Epoch"],
    resumo_sementes["Grid_RMSE_medio"],
    yerr=resumo_sementes["Grid_RMSE_desvio"],
    marker="o",
    capsize=5,
    label="Grid RMSE"
)

plt.errorbar(
    resumo_sementes["Epoch"],
    resumo_sementes["Test_RMSE_medio"],
    yerr=resumo_sementes["Test_RMSE_desvio"],
    marker="s",
    capsize=5,
    label="Test RMSE"
)

plt.xlabel("Épocas")
plt.ylabel("RMSE médio ± desvio padrão")

plt.title("Influência das sementes aleatórias")

plt.xticks(EPOCAS_SEMENTES)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    PASTA_FIGURAS / "analise_sementes_3000.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(PASTA_FIGURAS / "analise_sementes_3000.pdf", bbox_inches="tight")
plt.show()


# %% [markdown]
# ## L. Comparação da profundidade
#
# A seguir mantemos a implementação original de 1, 2 ou 3 camadas ocultas. Assim os checkpoints e os nomes dos parâmetros antigos continuam compatíveis.

# %%
# ============================================================
# 20. ANÁLISE DA PROFUNDIDADE DA REDE NEURAL
# ============================================================
# Rede neural com profundidade configurável

class FunctionPredictorDepth(nn.Module):

    def __init__(self, input_size, hidden_size, output_size, depth):

        super().__init__()

        self.func = nn.Tanh()

        # Primeira camada oculta
        self.fc1 = nn.Linear(input_size, hidden_size)

        # Camadas adicionais, quando necessárias
        if depth >= 2:
            self.fc2 = nn.Linear(hidden_size, hidden_size)

        if depth >= 3:
            self.fc3 = nn.Linear(hidden_size, hidden_size)

        # Camada de saída
        self.fc_out = nn.Linear(hidden_size, output_size)

        self.depth = depth

    def forward(self, x):

        out = self.func(self.fc1(x))

        if self.depth >= 2:
            out = self.func(self.fc2(out))

        if self.depth >= 3:
            out = self.func(self.fc3(out))

        out = self.fc_out(out)

        return out


# %%
# ============================================================
# 21. COMPARAÇÃO DA PROFUNDIDADE
# ============================================================

PROFUNDIDADES = [1, 2, 3]
SEMENTES_DEPTH = [0, 1, 2, 3, 4]
EPOCAS_DEPTH = [100, 250, 500]

resultados_depth = []

for seed in SEMENTES_DEPTH:

    torch.manual_seed(seed)

    dataset = FunctionDataset(num_samples=30)

    train_data, test_data = random_split(
        dataset, [20, 10],
        generator=torch.Generator().manual_seed(seed)
    )

    X_train_depth = dataset.features[train_data.indices]
    Y_train_depth = dataset.targets[train_data.indices]

    X_test_depth = dataset.features[test_data.indices]
    Y_test_depth = dataset.targets[test_data.indices]

    for depth in PROFUNDIDADES:

        torch.manual_seed(seed)

        # Criar a rede
        modelo = FunctionPredictorDepth(2, 32, 1, depth)

        # Função de custo e otimizador
        criterio = nn.MSELoss()
        otimizador = optim.Adam(modelo.parameters(), lr=0.001)

        # Mesmo embaralhamento para cada arquitetura
        loader = DataLoader(
            train_data,
            batch_size=5,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed + 100)
        )

        for epoch in range(1, 501):

            modelo.train()

            for features, y_true in loader:

                y_pred = modelo(features)
                loss = criterio(y_pred, y_true)

                otimizador.zero_grad()
                loss.backward()
                otimizador.step()

            if epoch in EPOCAS_DEPTH:

                modelo.eval()

                with torch.no_grad():

                    pred_test = modelo(X_test_depth)
                    pred_grid = modelo(X_grid)

                    rmse_test = torch.sqrt(
                        criterio(pred_test, Y_test_depth)
                    ).item()

                    rmse_grid = torch.sqrt(
                        criterio(pred_grid, Y_grid)
                    ).item()

                resultados_depth.append({
                    "Seed": seed,
                    "Depth": depth,
                    "Epoch": epoch,
                    "Test_RMSE": rmse_test,
                    "Grid_RMSE": rmse_grid
                })

                torch.save(
                    modelo.state_dict(),
                    PASTA_MODELOS /
                    f"depth{depth}_seed{seed}_epoch{epoch}.pth"
                )

    print(f"Semente {seed} concluída!")


# Salvar tabela completa
tabela_depth = pd.DataFrame(resultados_depth)

tabela_depth.to_csv(
    PASTA_TABELAS / "comparacao_depth.csv",
    index=False
)


# %%
# ============================================================
# 22. RESUMO DA ANÁLISE DE PROFUNDIDADE
# ============================================================

resumo_depth = tabela_depth.groupby(
    ["Depth", "Epoch"]
).agg(
    Test_RMSE_medio=("Test_RMSE", "mean"),
    Test_RMSE_desvio=("Test_RMSE", "std"),
    Grid_RMSE_medio=("Grid_RMSE", "mean"),
    Grid_RMSE_desvio=("Grid_RMSE", "std")
).reset_index()

display(resumo_depth.round(5))

resumo_depth.to_csv(
    PASTA_TABELAS / "resumo_depth.csv",
    index=False
)


# %% [markdown]
# ## M. Comparação das funções de ativação
#
# Usamos ReLU, Tanh e SiLU com três larguras e três profundidades. O resultado é exploratório: **100 épocas fixas** não asseguram convergência igual de todas as redes.

# %%
# ============================================================
# 23. REDE NEURAL COM ATIVAÇÕES CONFIGURÁVEIS
# ============================================================

class FunctionPredictorActivation(nn.Module):

    def __init__(self, input_size, hidden_size,
                 output_size, depth, activation):

        super().__init__()

        # Escolher a função de ativação
        if activation == "ReLU":
            self.func = nn.ReLU()

        elif activation == "Tanh":
            self.func = nn.Tanh()

        elif activation == "SiLU":
            self.func = nn.SiLU()

        else:
            raise ValueError("Ativação não suportada")

        # Criar as camadas ocultas
        self.layers = nn.ModuleList()

        self.layers.append(
            nn.Linear(input_size, hidden_size)
        )

        for i in range(depth - 1):
            self.layers.append(
                nn.Linear(hidden_size, hidden_size)
            )

        # Camada de saída
        self.fc_out = nn.Linear(hidden_size, output_size)

    def forward(self, x):

        out = x

        for layer in self.layers:
            out = self.func(layer(out))

        out = self.fc_out(out)

        return out


# %%
# ============================================================
# 24. COMPARAÇÃO DAS FUNÇÕES DE ATIVAÇÃO
# ============================================================

ATIVACOES = ["ReLU", "Tanh", "SiLU"]
LARGURAS = [8, 32, 128]
PROFUNDIDADES = [1, 2, 3]

SEMENTES_ATIVACOES = [0, 1, 2]
NUM_EPOCHS_ATIVACOES = 100

resultados_ativacoes = []

criterio = nn.MSELoss()

# Usar a mesma malha X_grid / Y_grid em todos os experimentos.

# ============================================================
# LOOP DOS EXPERIMENTOS
# ============================================================

for seed in SEMENTES_ATIVACOES:

    # Gerar dados para esta semente
    torch.manual_seed(seed)

    dataset = FunctionDataset(num_samples=30)

    train_data, test_data = random_split(
        dataset, [20, 10],
        generator=torch.Generator().manual_seed(seed)
    )

    X_train_act = dataset.features[train_data.indices]
    Y_train_act = dataset.targets[train_data.indices]

    X_test_act = dataset.features[test_data.indices]
    Y_test_act = dataset.targets[test_data.indices]

    for ativacao in ATIVACOES:

        for depth in PROFUNDIDADES:

            for largura in LARGURAS:

                # Inicialização reproduzível
                torch.manual_seed(seed)

                modelo = FunctionPredictorActivation(
                    2, largura, 1, depth, ativacao
                )

                otimizador = optim.Adam(
                    modelo.parameters(), lr=0.001
                )

                loader = DataLoader(
                    train_data,
                    batch_size=5,
                    shuffle=True,
                    generator=torch.Generator().manual_seed(seed + 100)
                )

                # Treinamento
                for epoch in range(NUM_EPOCHS_ATIVACOES):

                    modelo.train()

                    for features, y_true in loader:

                        y_pred = modelo(features)

                        loss = criterio(y_pred, y_true)

                        otimizador.zero_grad()
                        loss.backward()
                        otimizador.step()

                # Avaliação final
                modelo.eval()

                with torch.no_grad():

                    pred_train = modelo(X_train_act)
                    pred_test = modelo(X_test_act)
                    pred_grid = modelo(X_grid)

                    train_rmse = torch.sqrt(
                        criterio(pred_train, Y_train_act)
                    ).item()

                    test_rmse = torch.sqrt(
                        criterio(pred_test, Y_test_act)
                    ).item()

                    grid_rmse = torch.sqrt(
                        criterio(pred_grid, Y_grid)
                    ).item()

                parametros = sum(
                    p.numel() for p in modelo.parameters()
                )

                resultados_ativacoes.append({

                    "Seed": seed,
                    "Ativacao": ativacao,
                    "Depth": depth,
                    "Largura": largura,
                    "Parametros": parametros,
                    "Epochs": NUM_EPOCHS_ATIVACOES,
                    "Train_RMSE": train_rmse,
                    "Test_RMSE": test_rmse,
                    "Grid_RMSE": grid_rmse

                })

    print(f"Semente {seed} concluída!")


# ============================================================
# SALVAR OS RESULTADOS
# ============================================================

tabela_ativacoes = pd.DataFrame(resultados_ativacoes)

tabela_ativacoes.to_csv(
    PASTA_TABELAS / "comparacao_ativacoes.csv",
    index=False
)

# Calcular médias e desvios entre sementes
resumo_ativacoes = tabela_ativacoes.groupby(
    ["Ativacao", "Depth", "Largura"]
).agg(
    Grid_RMSE_medio=("Grid_RMSE", "mean"),
    Grid_RMSE_desvio=("Grid_RMSE", "std"),
    Test_RMSE_medio=("Test_RMSE", "mean"),
    Test_RMSE_desvio=("Test_RMSE", "std")
).reset_index()

display(resumo_ativacoes.round(4))

resumo_ativacoes.to_csv(
    PASTA_TABELAS / "resumo_ativacoes.csv",
    index=False
)

print("Experimento concluído!")


# %%
# ============================================================
# 25. MAPAS DE CALOR DAS FUNÇÕES DE ATIVAÇÃO
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Escala comum para comparação
vmin = resumo_ativacoes["Grid_RMSE_medio"].min()
vmax = resumo_ativacoes["Grid_RMSE_medio"].max()

for ax, ativacao in zip(axes, ATIVACOES):

    dados = resumo_ativacoes[
        resumo_ativacoes["Ativacao"] == ativacao
    ]

    matriz = dados.pivot(
        index="Depth",
        columns="Largura",
        values="Grid_RMSE_medio"
    )

    matriz = matriz.reindex(
        index=PROFUNDIDADES,
        columns=LARGURAS
    )

    mapa = ax.imshow(
        matriz.values,
        cmap="magma_r",
        vmin=vmin,
        vmax=vmax,
        aspect="auto"
    )

    # Identificar os valores em cada célula
    for i in range(len(PROFUNDIDADES)):
        for j in range(len(LARGURAS)):

            valor = matriz.iloc[i, j]

            cor = "white" if valor > (vmin+vmax)/2 else "black"

            ax.text(
                j, i, f"{valor:.2f}",
                ha="center",
                va="center",
                color=cor,
                fontsize=12
            )

    ax.set_title(ativacao)
    ax.set_xticks(range(len(LARGURAS)), LARGURAS)
    ax.set_yticks(range(len(PROFUNDIDADES)), PROFUNDIDADES)

    ax.set_xlabel("Largura")
    ax.set_ylabel("Profundidade")


fig.colorbar(
    mapa,
    ax=axes,
    label="Grid RMSE médio",
    shrink=0.85
)

fig.suptitle(
    "Influência da arquitetura e função de ativação",
    fontsize=14
)

# Guardar a figura
fig.savefig(
    PASTA_FIGURAS / "heatmap_ativacoes.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    PASTA_FIGURAS / "heatmap_ativacoes.pdf",
    bbox_inches="tight"
)

plt.show()


# %% [markdown]
# ## N. Modelo 32×32 em 2000 épocas: quatro figuras finais
#
# A rede foi guardada na seção I ao chegar à época 2000. Aqui carregamos **esse mesmo checkpoint**, verificamos as métricas e produzimos as quatro figuras finais em PNG e PDF. Não treinamos um novo modelo.

# %%
# Configuração específica deste pós-processamento
EPOCA_CORTE = 2000
TAXA_APRENDIZADO_2000 = 0.001  # Mesma taxa da seção de treinamento
LARGURAS_COMPARACAO = [16, 32, 64, 128]
PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)
PASTA_TABELAS.mkdir(parents=True, exist_ok=True)
PASTA_MODELOS.mkdir(parents=True, exist_ok=True)


def salvar_figura(fig, nome):
    for extensao in ("png", "pdf"):
        fig.savefig(
            PASTA_FIGURAS / f"{nome}.{extensao}",
            dpi=300 if extensao == "png" else None,
            bbox_inches="tight"
        )


# %% [markdown]
# **Figura 1:** MSE de treinamento e de teste; a linha vertical marca o corte de 2000 épocas, não um ótimo global comprovado.

# %%
# =============================================================
# FIGURA 1 — EVOLUÇÃO DO MSE, REDE 32x32 (ATÉ 5000 ÉPOCAS)
# Os dados vêm do histórico JÁ salvo pelo Notebook.
# =============================================================

arquivo_32 = PASTA_TABELAS / f"historico_Tanh_32x32_seed{SEED}.csv"
if not arquivo_32.exists():
    raise FileNotFoundError(
        f"Histórico ausente: {arquivo_32}. Execute as seções 8–9 do Notebook."
    )

historico_32 = pd.read_csv(arquivo_32)
assert {"Epoch", "Train_MSE", "Test_MSE"}.issubset(historico_32.columns)
assert (historico_32["Epoch"] == EPOCA_CORTE).any()

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(historico_32["Epoch"], historico_32["Train_MSE"],
        label="Treinamento", linewidth=1.5)
ax.plot(historico_32["Epoch"], historico_32["Test_MSE"],
        label="Teste", linewidth=1.5, linestyle="--")
ax.axvline(EPOCA_CORTE, color="black", linestyle=":", linewidth=1.5,
           label=f"Corte analisado: {EPOCA_CORTE} épocas")
ax.set_yscale("log")
ax.set_xlim(1, int(historico_32["Epoch"].max()))
ax.set_xlabel("Épocas")
ax.set_ylabel("MSE (escala logarítmica)")
ax.set_title("Evolução do MSE — rede 32×32")
ax.grid(True, which="both", alpha=0.25)
ax.legend()
fig.tight_layout()
salvar_figura(fig, "mse_epocas_32x32")
plt.show()


# %% [markdown]
# **Figura 2:** comparação de MSE entre as quatro larguras. A rede 32×32 é a configuração adotada por simplicidade, não necessariamente a de menor erro de teste.

# %%
# =============================================================
# FIGURA 2 — ARQUITETURAS NA ÉPOCA 2000
# O Notebook possui históricos de Train/Test MSE em cada época,
# mas NÃO possui Grid MSE em 2000 para todas as larguras.
# =============================================================

linhas_comparacao = []
for largura in LARGURAS_COMPARACAO:
    arquivo = PASTA_TABELAS / f"historico_Tanh_{largura}x{largura}_seed{SEED}.csv"
    if not arquivo.exists():
        raise FileNotFoundError(f"Histórico ausente: {arquivo}")
    h = pd.read_csv(arquivo)
    registro = h.loc[h["Epoch"] == EPOCA_CORTE]
    if len(registro) != 1:
        raise ValueError(f"Época {EPOCA_CORTE} ausente em {arquivo.name}")
    r = registro.iloc[0]
    linhas_comparacao.append({
        "Arquitetura": f"{largura}×{largura}",
        "Neuronios": largura,
        "Epoch": EPOCA_CORTE,
        "Train_MSE": float(r["Train_MSE"]),
        "Test_MSE": float(r["Test_MSE"]),
        "Test_RMSE": float(np.sqrt(r["Test_MSE"])),
    })

comparacao_2000 = pd.DataFrame(linhas_comparacao)
comparacao_2000.to_csv(
    PASTA_TABELAS / "comparacao_arquiteturas_2000.csv", index=False
)
print("\nComparação das arquiteturas em 2000 épocas:")
print(comparacao_2000.to_string(index=False, float_format=lambda v: f"{v:.6f}"))

rotulos = comparacao_2000["Arquitetura"].tolist()
indices = np.arange(len(rotulos))
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)

for ax, coluna, titulo in (
    (axs[0], "Train_MSE", "(a) Ajuste ao treinamento"),
    (axs[1], "Test_MSE", "(b) Erro nos dados de teste"),
):
    barras = ax.bar(indices, comparacao_2000[coluna], alpha=0.85)
    barras[1].set_edgecolor("black")
    barras[1].set_linewidth(2.2)  # 32x32: arquitetura adotada, não necessariamente ótima
    ax.set_xticks(indices, rotulos)
    ax.set_xlabel("Neurônios por camada oculta")
    ax.set_ylabel("MSE" + (" (escala log)" if coluna == "Train_MSE" else ""))
    ax.set_title(titulo)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    if coluna == "Train_MSE":
        ax.set_yscale("log")

fig.suptitle("Comparação das arquiteturas — 2000 épocas (Tanh)")
salvar_figura(fig, "comparacao_arquiteturas_2000")
plt.show()


# %% [markdown]
# **Avaliação da rede adotada:** verificamos que os pesos de 2000 épocas geram o mesmo MSE do histórico de treinamento.

# %%
# =============================================================
# RECUPERAR OU REPRODUZIR O MODELO 32x32 NA ÉPOCA 2000
# ATENÇÃO: o checkpoint 'modelo_seed0_epoch2000.pth' corresponde
# a OUTRO experimento; não deve substituir este modelo.
# =============================================================

X_train_2000 = full_dataset.features[train_dataset.indices]
Y_train_2000 = full_dataset.targets[train_dataset.indices]
X_test_2000 = full_dataset.features[test_dataset.indices]
Y_test_2000 = full_dataset.targets[test_dataset.indices]

# Malha própria, independente de variáveis globais sobrescritas
x1_2000 = torch.linspace(-3, 3, 100)
x2_2000 = torch.linspace(-3, 3, 100)
X1_2000, X2_2000 = torch.meshgrid(x1_2000, x2_2000, indexing="ij")
X_grid_2000 = torch.stack(
    (X1_2000.reshape(-1), X2_2000.reshape(-1)), dim=1
)
Y_grid_2000 = funcao_peaks(X_grid_2000[:, 0], X_grid_2000[:, 1]).unsqueeze(1)

# Este checkpoint foi salvo na comparação das arquiteturas (seção I).
checkpoint_2000 = PASTA_MODELOS / f"modelo_Tanh_32x32_seed{SEED}_epoch2000.pth"
assert checkpoint_2000.exists(), "Execute a seção I para salvar a rede na época 2000."

modelo_2000 = FunctionPredictor(2, 32, 32, 1)
modelo_2000.load_state_dict(
    torch.load(checkpoint_2000, map_location="cpu", weights_only=True)
)
print("Checkpoint de 2000 épocas recuperado da comparação das arquiteturas.")

modelo_2000.eval()
with torch.no_grad():
    pred_train_2000 = modelo_2000(X_train_2000)
    pred_test_2000 = modelo_2000(X_test_2000)
    pred_grid_2000 = modelo_2000(X_grid_2000)

mse_train_2000 = nn.functional.mse_loss(pred_train_2000, Y_train_2000).item()
mse_test_2000 = nn.functional.mse_loss(pred_test_2000, Y_test_2000).item()
mse_grid_2000 = nn.functional.mse_loss(pred_grid_2000, Y_grid_2000).item()

resumo_2000 = pd.DataFrame([{
    "Modelo": "Tanh_32x32", "Epoch": EPOCA_CORTE,
    "Train_MSE": mse_train_2000, "Test_MSE": mse_test_2000,
    "Grid_MSE": mse_grid_2000,
    "Train_RMSE": np.sqrt(mse_train_2000),
    "Test_RMSE": np.sqrt(mse_test_2000),
    "Grid_RMSE": np.sqrt(mse_grid_2000),
}])
resumo_2000.to_csv(
    PASTA_TABELAS / "resumo_modelo_32x32_2000.csv", index=False
)
print("\nResumo do modelo 32×32 (2000 épocas):")
print(resumo_2000.to_string(index=False, float_format=lambda v: f"{v:.6f}"))

# Conferência com o histórico original de 32x32
referencia_2000 = historico_32.loc[
    historico_32["Epoch"] == EPOCA_CORTE
].iloc[0]
for coluna, valor in (("Train_MSE", mse_train_2000), ("Test_MSE", mse_test_2000)):
    assert np.isclose(valor, referencia_2000[coluna], atol=1e-5, rtol=1e-3), (
        f"Erro de {coluna}: checkpoint e histórico não coincidem"
    )
print("Modelo e histórico de 2000 épocas: conferidos.")

# Matrizes para os mapas; mesma ordem da malha 'ij'
x1_np = X1_2000.numpy()
x2_np = X2_2000.numpy()
Z_verdadeira = Y_grid_2000.numpy().reshape(100, 100)
Z_predita = pred_grid_2000.numpy().reshape(100, 100)
Z_erro = np.abs(Z_verdadeira - Z_predita)

treino_np = X_train_2000.numpy()
teste_np = X_test_2000.numpy()


def marcar_amostras(ax):
    ax.scatter(treino_np[:, 0], treino_np[:, 1], s=23, c="black",
               edgecolors="white", linewidths=0.6, label="Treino (20)", zorder=4)
    ax.scatter(teste_np[:, 0], teste_np[:, 1], s=34, marker="s",
               facecolors="none", edgecolors="red", linewidths=1.3,
               label="Teste (10)", zorder=4)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)


# %% [markdown]
# **Figura 3:** função verdadeira e função prevista no mesmo domínio e com a mesma escala de cores. Os marcadores identificam os pontos de treinamento e teste.

# %%
# =============================================================
# FIGURA 3 — FUNÇÃO VERDADEIRA × PREDITA NA ÉPOCA 2000
# Escala de cores IDÊNTICA entre os dois painéis.
# =============================================================

niveis = np.linspace(
    min(Z_verdadeira.min(), Z_predita.min()),
    max(Z_verdadeira.max(), Z_predita.max()), 41
)
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
for ax, Z, titulo in zip(
    axs, (Z_verdadeira, Z_predita),
    ("(a) Função verdadeira", "(b) Rede 32×32 — 2000 épocas")
):
    mapa = ax.contourf(x1_np, x2_np, Z, levels=niveis, cmap="viridis", extend="both")
    marcar_amostras(ax)
    ax.set_title(titulo)
axs[0].legend(loc="upper left", fontsize=8)
fig.colorbar(mapa, ax=axs, shrink=0.87, label="Valor da função")
salvar_figura(fig, "funcao_verdadeira_vs_predita_32x32_2000")
plt.show()


# %% [markdown]
# **Figura 4:** erro absoluto espacial da rede de 2000 épocas. Um valor próximo de zero indica boa aproximação naquele ponto.

# %%
# =============================================================
# FIGURA 4 — ERRO ABSOLUTO NA MALHA (MODELO 2000 ÉPOCAS)
# =============================================================

fig, ax = plt.subplots(figsize=(7, 5.8), constrained_layout=True)
mapa_erro = ax.contourf(
    x1_np, x2_np, Z_erro, levels=np.linspace(0, Z_erro.max(), 36), cmap="viridis"
)
marcar_amostras(ax)
ax.set_title("Erro absoluto — rede 32×32, 2000 épocas")
ax.legend(loc="upper left", fontsize=9)
fig.colorbar(mapa_erro, ax=ax, shrink=0.9, label=r"$|y_{\mathrm{verdadeiro}}-y_{\mathrm{predito}}|$")
salvar_figura(fig, "erro_absoluto_32x32_2000")
plt.show()

print("\nQuatro figuras salvas em PNG e PDF na pasta:", PASTA_FIGURAS.resolve())


# %% [markdown]
# ## O. Auditorias e interpretação final
#
# Uma verificação independente recalcula o RMSE de um checkpoint e compara com os valores registrados. Guardamos também uma síntese das conclusões, sem confundir treinamento com generalização.

# %%
# Verificação independente do cálculo do RMSE

model_seed.eval()

with torch.no_grad():
    y_pred = model_seed(X_grid)

rmse_pytorch = torch.sqrt(
    nn.MSELoss()(y_pred, Y_grid)
).item()

rmse_manual = torch.sqrt(
    torch.mean((y_pred - Y_grid)**2)
).item()

print("RMSE PyTorch:", rmse_pytorch)
print("RMSE manual :", rmse_manual)

assert np.isclose(rmse_pytorch, rmse_manual)

print("Cálculo verificado!")


# %%
# ============================================================
# AUDITORIA: VERIFICAR MODELO E RMSE SALVOS
# ============================================================

SEED_CHECK = 0
EPOCH_CHECK = 100

# 1. Recuperar os mesmos dados
torch.manual_seed(SEED_CHECK)

dataset_check = FunctionDataset(num_samples=30)

train_check, test_check = random_split(
    dataset_check,
    [20, 10],
    generator=torch.Generator().manual_seed(SEED_CHECK)
)

X_test_check = dataset_check.features[test_check.indices]
Y_test_check = dataset_check.targets[test_check.indices]


# 2. Recuperar o modelo salvo
modelo_check = FunctionPredictor(2, 32, 32, 1)

arquivo = (
    PASTA_MODELOS /
    f"modelo_seed{SEED_CHECK}_epoch{EPOCH_CHECK}.pth"
)

modelo_check.load_state_dict(
    torch.load(
        arquivo,
        map_location="cpu",
        weights_only=True
    )
)

modelo_check.eval()


# 3. Calcular as previsões
with torch.no_grad():

    pred_test = modelo_check(X_test_check)
    pred_grid = modelo_check(X_grid)


# 4. Verificar as dimensões
assert pred_test.shape == Y_test_check.shape
assert pred_grid.shape == Y_grid.shape

print("Dimensões verificadas:")
print("Test:", pred_test.shape)
print("Grid:", pred_grid.shape)


# 5. Calcular o RMSE por dois métodos
rmse_test = torch.sqrt(
    torch.mean((pred_test - Y_test_check)**2)
).item()

rmse_grid = torch.sqrt(
    torch.mean((pred_grid - Y_grid)**2)
).item()

rmse_numpy = np.sqrt(
    np.mean(
        (pred_grid.numpy() - Y_grid.numpy())**2
    )
)

print("\nRESULTADOS RECALCULADOS")
print(f"Test RMSE   : {rmse_test:.6f}")
print(f"Grid RMSE   : {rmse_grid:.6f}")
print(f"Grid NumPy  : {rmse_numpy:.6f}")

assert np.isclose(rmse_grid, rmse_numpy)

# 6. Comparar com o registro original
registro = tabela_sementes[
    (tabela_sementes["Seed"] == SEED_CHECK) &
    (tabela_sementes["Epoch"] == EPOCH_CHECK)
].iloc[0]

print("\nRESULTADOS ARMAZENADOS")
print(f"Test RMSE   : {registro['Test_RMSE']:.6f}")
print(f"Grid RMSE   : {registro['Grid_RMSE']:.6f}")

assert np.isclose(
    rmse_grid,
    registro["Grid_RMSE"],
    atol=1e-4
)

assert np.isclose(
    rmse_test,
    registro["Test_RMSE"],
    atol=1e-4
)

print("\nAuditoria concluída com sucesso!")


# %% [markdown]
# ### Interpretação final
#
# - **Ajuste:** o MSE de treinamento pode chegar perto de zero quando a rede aprende bem os vinte pontos.
# - **Generalização:** isso não garante que os máximos e mínimos da função *peaks* sejam reproduzidos em regiões com poucas observações.
# - **Épocas:** 2000 são um ponto de corte prático para estudar o ajuste e economizar iterações em relação a 5000. Não são o mínimo de erro da malha demonstrado.
# - **Arquitetura:** 32×32 é a configuração escolhida pela simplicidade do modelo; a comparação de teste não prova que seja a melhor em todos os cenários.
# - **Próximo exercício:** reutilize `FunctionDataset` (trocando a função), `FunctionPredictor`, o laço de treinamento e os gráficos básicos. Não é necessário mudar a forma de escrever o programa.
