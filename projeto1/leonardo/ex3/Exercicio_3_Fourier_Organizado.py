# %% [markdown]
# # Exercício 3 — continuação: MLP convencional versus MLP Fourier
#
# **Objetivo:** manter os mesmos 30 pontos de treino e 20 pontos de teste
# do Exercício 3. Comparar o modelo convencional validado anteriormente
# com uma rede que usa a parte quadrática e os senos/cossenos conhecidos.
#
# Este Notebook **não repete** os treinamentos convencionais de 32×32,
# 64×64 e 128×128. Eles permanecem documentados no Notebook de referência.
# Usamos o checkpoint selecionado por validação cruzada do projeto anterior.
#
# A escolha da frequência é realizada **somente nos 30 pontos de treino**;
# o teste fica reservado à avaliação final.

# %% [markdown]
# ## 01. Bibliotecas, pastas e sementes

# %%
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.set_num_threads(1)
SEED = 0
np.random.seed(SEED)
torch.manual_seed(SEED)
try:
    PASTA_PROJETO = Path(__file__).resolve().parent
except NameError:
    PASTA_PROJETO = Path.cwd()
PASTA_RESULTADOS = PASTA_PROJETO/'Resultados'
PASTA_MODELOS = PASTA_RESULTADOS/'Modelos'
PASTA_TABELAS = PASTA_RESULTADOS/'Tabelas'
PASTA_FIGURAS = PASTA_RESULTADOS/'Figuras'
for pasta in [PASTA_MODELOS, PASTA_TABELAS, PASTA_FIGURAS]:
    pasta.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 02. Mesmos 30 pontos de treino e 20 de teste
#
# As sementes 100 e 200 reproduzem exatamente os conjuntos da versão
# anterior. A malha 101×101 é usada apenas para diagnosticar a superfície.

# %%
def funcao_verdadeira(X):
    x1 = X[:, 0:1]
    x2 = X[:, 1:2]
    return x1**2 + x2**2 - 10*(torch.cos(torch.pi*x1)+torch.cos(torch.pi*x2))

X_train = 10*torch.rand((30, 2), generator=torch.Generator().manual_seed(100))-5
X_test = 10*torch.rand((20, 2), generator=torch.Generator().manual_seed(200))-5
Y_train = funcao_verdadeira(X_train)
Y_test = funcao_verdadeira(X_test)
media_train = Y_train.mean()
desvio_train = Y_train.std(unbiased=False)
eixo = torch.linspace(-5, 5, 101)
XX, YY = torch.meshgrid(eixo, eixo, indexing='xy')
X_grid = torch.stack([XX.reshape(-1), YY.reshape(-1)], dim=1)
Y_grid = funcao_verdadeira(X_grid)
Z_real = Y_grid.numpy().reshape(101, 101)
print('Treino:', X_train.shape, '| teste:', X_test.shape, '| malha:', X_grid.shape)

# %% [markdown]
# ## 03. Recuperar a rede convencional sem retreiná-la
#
# A classe é mantida com os mesmos nomes dos parâmetros do Notebook
# original, permitindo ler o arquivo `.pth` sem conversões.

# %%
class FunctionPredictor(nn.Module):
    def __init__(self, largura=64):
        super().__init__()
        self.fc1 = nn.Linear(2, largura)
        self.fc2 = nn.Linear(largura, largura)
        self.fc_out = nn.Linear(largura, 1)

    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc_out(x)


def predizer(modelo, X):
    # A rede anterior foi treinada com x/5 e y padronizado
    return modelo(X/5)*desvio_train + media_train


def parametros(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


def salvar_figura(nome):
    plt.savefig(PASTA_FIGURAS/(nome+'.png'), dpi=250, bbox_inches='tight')
    plt.savefig(PASTA_FIGURAS/(nome+'.pdf'), bbox_inches='tight')
    plt.show()
    plt.close()


def previsao_baseline(X, nome='quadratico'):
    c = (Y_train-X_train[:, 0:1]**2-X_train[:, 1:2]**2).mean()
    return X[:, 0:1]**2+X[:, 1:2]**2+c

arquivo_cv = PASTA_TABELAS/'validacao_cruzada_5folds.csv'
if not arquivo_cv.exists():
    raise FileNotFoundError('Falta validacao_cruzada_5folds.csv: extraia o pacote completo.')
tabela_cv = pd.read_csv(arquivo_cv)
melhor = (tabela_cv.groupby(['Largura', 'Epoch']).Valid_MSE
          .mean().sort_values()).index[0]
largura_final, epoca_final = map(int, melhor)
arquivo_mlp = PASTA_MODELOS/f'Tanh_{largura_final}x{largura_final}_epoch{epoca_final}.pth'
if not arquivo_mlp.exists():
    raise FileNotFoundError(f'Checkpoint convencional ausente: {arquivo_mlp.name}')
modelo_final = FunctionPredictor(largura_final)
modelo_final.load_state_dict(torch.load(arquivo_mlp, map_location='cpu', weights_only=True))
modelo_final.eval()
print(f'MLP convencional recuperada: {largura_final}×{largura_final}, {epoca_final} épocas')
# %% [markdown]
# ## 14. Novo modelo: conhecimento da forma da função
#
# **Mantenha a MLP convencional anterior.** Agora testamos uma segunda
# abordagem usando a forma conhecida da função Rastrigin.
#
# A função é a soma de uma parábola e de oscilações periódicas:
#
# $y=x_1^2+x_2^2-10[\cos(\pi x_1)+\cos(\pi x_2)]$.
#
# No novo modelo, a parábola é calculada diretamente e a rede aprende
# **somente a parte oscilatória**. Em vez de receber $x_1,x_2$ diretamente,
# recebe quatro valores: seno e cosseno de cada coordenada.
#
# Isso é **conhecimento matemático prévio**, não uma descoberta espontânea
# da MLP nem uma PINN com equações diferenciais. Os **30 pontos de treino**
# e **20 de teste** continuam exatamente os mesmos das seções anteriores.

# %%
# Configuração específica do estudo de Fourier
OMEGAS_TESTE = [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00]
EPOCAS_FOURIER = 3000
SEMENTES_FOURIER = [0, 1, 2, 3, 4]
EPOCAS_REGISTRO = [100, 250, 500, 1000, 1500, 2000, 2500, 3000]
PASTA_FOURIER = PASTA_MODELOS / 'Fourier'
PASTA_FOURIER.mkdir(parents=True, exist_ok=True)

# %%
def caracteristicas_fourier(X, omega):
    # As quatro entradas descrevem as oscilações nas duas direções
    x1 = X[:, 0:1]
    x2 = X[:, 1:2]
    return torch.cat([
        torch.sin(omega*x1),
        torch.cos(omega*x1),
        torch.sin(omega*x2),
        torch.cos(omega*x2)
    ], dim=1)


class ModeloFourier(nn.Module):
    def __init__(self, omega):
        super().__init__()
        self.omega = float(omega)
        self.rede = nn.Sequential(
            nn.Linear(4, 16),
            nn.Tanh(),
            nn.Linear(16, 16),
            nn.Tanh(),
            nn.Linear(16, 1)
        )

    def forward(self, X):
        x1 = X[:, 0:1]
        x2 = X[:, 1:2]
        parabola = x1**2 + x2**2
        entradas = caracteristicas_fourier(X, self.omega)
        oscilacao = 10*self.rede(entradas)
        return parabola + oscilacao


def mse_original(y_pred, y_true):
    return float(torch.mean((y_pred-y_true)**2))


def rmse_original(y_pred, y_true):
    return float(torch.sqrt(torch.mean((y_pred-y_true)**2)))


print('Parâmetros da MLP Fourier:', parametros(ModeloFourier(torch.pi)))

# %% [markdown]
# ## 15. Escolha da frequência: validação cruzada
#
# Verificamos se a frequência $\omega=\pi$ é a mais adequada. Cada
# candidato é avaliado em cinco folds: 24 pontos para treino e seis para
# validação. **Os 20 pontos de teste não são utilizados nessa escolha.**
# A frequência já é conhecida pelo enunciado, de modo que essa etapa
# serve principalmente para verificar o papel da periodicidade.

# %%
ARQUIVO_CV_FOURIER = PASTA_TABELAS / 'Fourier_validacao_frequencia.csv'

def calcular_cv_fourier():
    grupos = torch.randperm(30, generator=torch.Generator().manual_seed(311)).reshape(5, 6)
    linhas = []
    for fator in OMEGAS_TESTE:
        omega = fator*float(torch.pi)
        for fold in range(5):
            ids_val = grupos[fold]
            ids_treino = torch.cat([grupos[j] for j in range(5) if j != fold])
            X_t = X_train[ids_treino]
            Y_t = Y_train[ids_treino]
            X_v = X_train[ids_val]
            Y_v = Y_train[ids_val]

            # Resíduo normalizado pela amplitude conhecida 10
            parabola_t = X_t[:, 0:1]**2 + X_t[:, 1:2]**2
            residuo_t = (Y_t-parabola_t)/10

            torch.manual_seed(400+fold)
            modelo = ModeloFourier(omega)
            otimizador = torch.optim.Adam(modelo.parameters(), lr=0.003,
                                          weight_decay=1e-4)
            entradas_t = caracteristicas_fourier(X_t, omega)
            criterio = nn.MSELoss()

            for epoch in range(1500):
                modelo.train()
                previsao_residuo = modelo.rede(entradas_t)
                loss = criterio(previsao_residuo, residuo_t)
                otimizador.zero_grad()
                loss.backward()
                otimizador.step()

            modelo.eval()
            with torch.no_grad():
                previsao_val = modelo(X_v)
                mse_val = mse_original(previsao_val, Y_v)
            linhas.append({'Omega_sobre_pi': fator, 'Fold': fold,
                           'Valid_MSE': mse_val})
        print(f'Frequência {fator:.2f}π avaliada em 5 folds')
    return pd.DataFrame(linhas)

if not ARQUIVO_CV_FOURIER.exists():
    tabela_cv_fourier = calcular_cv_fourier()
    tabela_cv_fourier.to_csv(ARQUIVO_CV_FOURIER, index=False)
else:
    tabela_cv_fourier = pd.read_csv(ARQUIVO_CV_FOURIER)

resumo_cv_fourier = tabela_cv_fourier.groupby('Omega_sobre_pi').Valid_MSE.agg(['mean', 'std'])
FATOR_MELHOR = float(resumo_cv_fourier['mean'].idxmin())
OMEGA_FINAL = float(torch.pi)*FATOR_MELHOR
print('Frequência selecionada:', FATOR_MELHOR, '× pi')
print(resumo_cv_fourier.round(4).to_string())

# %%
fig, ax = plt.subplots(figsize=(8.8, 4.7))
ax.errorbar(resumo_cv_fourier.index.astype(str), resumo_cv_fourier['mean'],
            yerr=resumo_cv_fourier['std'], fmt='o-', capsize=4)
ax.set_yscale('log')
ax.set_xlabel('Frequência angular ω / π')
ax.set_ylabel('MSE de validação (escala log)')
ax.set_title('Fourier — seleção da frequência em 5 folds')
ax.grid(alpha=.3, which='both')
fig.tight_layout()
salvar_figura('14_fourier_validacao_frequencia')

# %% [markdown]
# ## 16. Treino de cinco redes Fourier e registro do MSE
#
# Usamos 30 pontos em lote completo (batch = 30), Adam, Tanh, duas camadas
# ocultas de 16 neurônios e 3.000 épocas. O alvo é o **resíduo periódico
# dividido por 10**, e os indicadores são reconvertidos à escala original.
#
# Guardamos também o modelo antes de um refinamento opcional com L-BFGS.
# O histórico de teste é apresentado **para diagnóstico**, não para
# escolher a frequência, as épocas ou a arquitetura.

# %%
ARQUIVO_HIST_FOURIER = PASTA_TABELAS / 'Fourier_historico_MSE.csv'
ARQUIVO_RESULTADOS_FOURIER = PASTA_TABELAS / 'Fourier_modelos_resultados.csv'


def treinar_rede_fourier(semente):
    torch.manual_seed(semente)
    modelo = ModeloFourier(OMEGA_FINAL)
    entradas_t = caracteristicas_fourier(X_train, OMEGA_FINAL)
    parabola = X_train[:, 0:1]**2 + X_train[:, 1:2]**2
    residuo_t = (Y_train-parabola)/10
    criterio = nn.MSELoss()
    otimizador = torch.optim.Adam(modelo.parameters(), lr=0.003,
                                  weight_decay=1e-4)
    historico = []

    for epoch in range(1, EPOCAS_FOURIER+1):
        modelo.train()
        previsao_residuo = modelo.rede(entradas_t)
        loss = criterio(previsao_residuo, residuo_t)
        otimizador.zero_grad()
        loss.backward()
        otimizador.step()

        if epoch in EPOCAS_REGISTRO:
            modelo.eval()
            with torch.no_grad():
                mse_train = mse_original(modelo(X_train), Y_train)
                mse_test = mse_original(modelo(X_test), Y_test)
                mse_grid = mse_original(modelo(X_grid), Y_grid)
            historico.append({'Semente': semente, 'Epoch': epoch,
                              'Train_MSE': mse_train, 'Test_MSE': mse_test,
                              'Grid_MSE': mse_grid})

    torch.save(modelo.state_dict(),
               PASTA_FOURIER/f'Fourier_seed{semente}_Adam.pth')

    # Refinamento final de 200 avaliações L-BFGS: etapa opcional, mas
    # aplicada igualmente às cinco redes para comparação consistente.
    otimizador_lbfgs = torch.optim.LBFGS(modelo.parameters(), lr=0.5,
                                        max_iter=200, history_size=50,
                                        line_search_fn='strong_wolfe')

    def fechamento():
        otimizador_lbfgs.zero_grad()
        loss = criterio(modelo.rede(entradas_t), residuo_t)
        loss.backward()
        return loss

    otimizador_lbfgs.step(fechamento)
    modelo.eval()
    torch.save(modelo.state_dict(),
               PASTA_FOURIER/f'Fourier_seed{semente}_Adam_LBFGS.pth')
    return pd.DataFrame(historico)

arquivos_modelos_fourier = [PASTA_FOURIER/f'Fourier_seed{s}_Adam_LBFGS.pth'
                           for s in SEMENTES_FOURIER]
if not (ARQUIVO_HIST_FOURIER.exists() and all(p.exists() for p in arquivos_modelos_fourier)):
    historicos = []
    for semente in SEMENTES_FOURIER:
        historicos.append(treinar_rede_fourier(semente))
        print(f'Fourier: semente {semente} concluída')
    tabela_hist_fourier = pd.concat(historicos, ignore_index=True)
    tabela_hist_fourier.to_csv(ARQUIVO_HIST_FOURIER, index=False)
else:
    tabela_hist_fourier = pd.read_csv(ARQUIVO_HIST_FOURIER)

# %% [markdown]
# ## 17. Comparação justa: MLP convencional e Fourier
#
# O modelo convencional de referência já foi selecionado por CV com
# 30 dados, e **seus pesos foram recuperados do projeto anterior**.
# O conjunto de teste continua reservado para a avaliação.
#
# O ensemble calcula a média das previsões de cinco redes treinadas
# independentemente. Não somamos os pesos das redes.

# %%
def carregar_fourier(semente, refinado=True):
    fase = 'Adam_LBFGS' if refinado else 'Adam'
    arquivo = PASTA_FOURIER/f'Fourier_seed{semente}_{fase}.pth'
    modelo = ModeloFourier(OMEGA_FINAL)
    modelo.load_state_dict(torch.load(arquivo, map_location='cpu', weights_only=True))
    modelo.eval()
    return modelo


def predizer_ensemble_fourier(X, refinado=True):
    previsoes = []
    with torch.no_grad():
        for semente in SEMENTES_FOURIER:
            modelo = carregar_fourier(semente, refinado)
            previsoes.append(modelo(X))
    return torch.stack(previsoes).mean(dim=0)

# Todas as métricas são calculadas em y original.
modelos_resultados = []
with torch.no_grad():
    previsoes = {
        'MLP convencional (CV)': (predizer(modelo_final, X_train),
                                  predizer(modelo_final, X_test),
                                  predizer(modelo_final, X_grid)),
        'Parábola + constante': (previsao_baseline(X_train, 'quadratico'),
                                 previsao_baseline(X_test, 'quadratico'),
                                 previsao_baseline(X_grid, 'quadratico')),
        'Fourier ensemble (Adam)': (predizer_ensemble_fourier(X_train, False),
                                    predizer_ensemble_fourier(X_test, False),
                                    predizer_ensemble_fourier(X_grid, False)),
        'Fourier ensemble (Adam+LBFGS)': (predizer_ensemble_fourier(X_train, True),
                                          predizer_ensemble_fourier(X_test, True),
                                          predizer_ensemble_fourier(X_grid, True))
    }

for nome, (p_train, p_test, p_grid) in previsoes.items():
    modelos_resultados.append({
        'Modelo': nome,
        'Train_MSE': mse_original(p_train, Y_train),
        'Test_MSE': mse_original(p_test, Y_test),
        'Grid_MSE': mse_original(p_grid, Y_grid),
        'Test_RMSE': rmse_original(p_test, Y_test),
        'Grid_RMSE': rmse_original(p_grid, Y_grid)
    })
tabela_modelos_fourier = pd.DataFrame(modelos_resultados)
tabela_modelos_fourier.to_csv(ARQUIVO_RESULTADOS_FOURIER, index=False)
print(tabela_modelos_fourier.round(6).to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(8.5, 4.7))
for coluna, nome in [('Train_MSE', 'Treino'), ('Test_MSE', 'Teste'), ('Grid_MSE', 'Malha')]:
    agrupado = tabela_hist_fourier.groupby('Epoch')[coluna].mean()
    ax.plot(agrupado.index, agrupado.values, 'o-', label=nome)
ax.set_yscale('log')
ax.set_xlabel('Épocas de Adam')
ax.set_ylabel('MSE (escala log, unidades originais)')
ax.set_title('Convergência Fourier — média de cinco sementes')
ax.grid(alpha=.25, which='both')
ax.legend()
fig.tight_layout()
salvar_figura('15_fourier_convergencia_MSE')

# %% [markdown]
# ## 18. Superfícies e mapas de erro
#
# A função original, a previsão convencional e o modelo Fourier recebem
# **a mesma escala de cores**. Os dois mapas de erro também usam uma
# mesma escala absoluta, para que a comparação seja quantitativa.

# %%
Z_fourier = previsoes['Fourier ensemble (Adam+LBFGS)'][2].numpy().reshape(101, 101)
Z_convencional = previsoes['MLP convencional (CV)'][2].numpy().reshape(101, 101)
minimo = min(Z_real.min(), Z_convencional.min(), Z_fourier.min())
maximo = max(Z_real.max(), Z_convencional.max(), Z_fourier.max())
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharex=True, sharey=True)
for ax, Z, titulo in zip(axes,
                         [Z_real, Z_convencional, Z_fourier],
                         ['Verdadeira', 'MLP convencional (CV)', 'MLP Fourier (ensemble 5)']):
    im = ax.imshow(Z, origin='lower', extent=[-5,5,-5,5],
                   vmin=minimo, vmax=maximo, cmap='viridis', aspect='equal')
    ax.scatter(X_train[:, 0], X_train[:, 1], s=10, color='black', edgecolor='white', lw=.2)
    ax.set_title(titulo, fontsize=10)
    ax.set_xlabel('$x_1$')
    ax.set_aspect('equal')
axes[0].set_ylabel('$x_2$')
fig.colorbar(im, ax=axes, shrink=.84, label='Valor de y')
salvar_figura('16_fourier_superficies_comparacao')

# %%
err_conv = np.abs(Z_real - Z_convencional)
err_fourier = np.abs(Z_real - Z_fourier)
erro_max = max(err_conv.max(), err_fourier.max())
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=True, sharey=True)
for ax, Z, titulo in zip(axes, [err_conv, err_fourier],
                         ['Erro absoluto: convencional', 'Erro absoluto: Fourier']):
    im = ax.imshow(Z, origin='lower', extent=[-5,5,-5,5],
                   vmin=0, vmax=erro_max, cmap='magma', aspect='equal')
    ax.set_title(titulo)
    ax.set_xlabel('$x_1$')
    ax.set_aspect('equal')
axes[0].set_ylabel('$x_2$')
fig.colorbar(im, ax=axes, shrink=.84, label='|y real - y previsto|')
salvar_figura('17_fourier_mapas_erro')

# %% [markdown]
# ## 19. Corte x2 = 0 e superfícies 3D
#
# O corte em $x_2=0$ não substitui a avaliação 2D, mas permite ver se
# os máximos e mínimos de Rastrigin foram reconstruídos.

# %%
x_corte = torch.linspace(-5, 5, 501).reshape(-1, 1)
X_corte = torch.cat([x_corte, torch.zeros_like(x_corte)], dim=1)
with torch.no_grad():
    Y_corte = funcao_verdadeira(X_corte).numpy().ravel()
    Y_corte_conv = predizer(modelo_final, X_corte).numpy().ravel()
    Y_corte_fourier = predizer_ensemble_fourier(X_corte, True).numpy().ravel()
plt.figure(figsize=(10, 4.8))
plt.plot(x_corte.numpy(), Y_corte, 'k--', lw=1.9, label='Função verdadeira')
plt.plot(x_corte.numpy(), Y_corte_conv, color='gray', lw=2, label='MLP convencional')
plt.plot(x_corte.numpy(), Y_corte_fourier, lw=1.8, label='MLP Fourier')
plt.xlabel('$x_1$ (com $x_2 = 0$)')
plt.ylabel('y')
plt.title('Comparação do corte unidimensional')
plt.grid(alpha=.3)
plt.legend()
plt.tight_layout()
salvar_figura('18_fourier_corte_x2_zero')

# %%
fig = plt.figure(figsize=(11, 4.5))
ax1 = fig.add_subplot(121, projection='3d')
ax2 = fig.add_subplot(122, projection='3d')
for ax, Z, titulo in [(ax1, Z_real, 'Função verdadeira'),
                      (ax2, Z_fourier, 'MLP Fourier (ensemble 5)')]:
    ax.plot_surface(XX.numpy(), YY.numpy(), Z, cmap='viridis',
                    rstride=3, cstride=3, linewidth=0,
                    vmin=minimo, vmax=maximo)
    ax.set_zlim(minimo, maximo)
    ax.set_xlabel('$x_1$')
    ax.set_ylabel('$x_2$')
    ax.set_zlabel('y')
    ax.set_title(titulo)
fig.tight_layout()
salvar_figura('19_fourier_superficies_3d')

# %% [markdown]
# ## 20. Comparação quantitativa e auditoria final
#
# Os resultados são de **predições realmente calculadas**, não de
# valores hipotéticos. O teste foi avaliado após a escolha da frequência.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
pos = np.arange(len(tabela_modelos_fourier))
nomes = ['MLP CV', 'Parábola', 'Fourier\nAdam', 'Fourier\n+LBFGS']
for ax, coluna, titulo in zip(axes, ['Test_RMSE', 'Grid_RMSE'],
                              ['20 pontos de teste', 'Malha 101×101']):
    ax.bar(pos, tabela_modelos_fourier[coluna])
    ax.set_xticks(pos, nomes)
    ax.set_ylabel('RMSE (unidade original)')
    ax.set_title(titulo)
    ax.grid(axis='y', alpha=.25)
fig.tight_layout()
salvar_figura('20_fourier_comparacao_RMSE')

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
for ax, nome in zip(axes, ['MLP convencional (CV)', 'Fourier ensemble (Adam+LBFGS)']):
    y_pred_test = previsoes[nome][1].numpy().ravel()
    y_true_test = Y_test.numpy().ravel()
    ax.scatter(y_true_test, y_pred_test, s=30)
    limites = [min(y_true_test.min(), y_pred_test.min()),
               max(y_true_test.max(), y_pred_test.max())]
    ax.plot(limites, limites, 'k--')
    ax.set_title(nome, fontsize=10)
    ax.set_xlabel('y verdadeiro (teste)')
    ax.grid(alpha=.25)
axes[0].set_ylabel('y previsto (teste)')
fig.tight_layout()
salvar_figura('21_fourier_predicoes_teste')

# %%
# Verificação independente do erro da malha por NumPy
pred_grid = previsoes['Fourier ensemble (Adam+LBFGS)'][2]
rmse_numpy = float(np.sqrt(np.mean((pred_grid.numpy()-Y_grid.numpy())**2)))
rmse_torch = rmse_original(pred_grid, Y_grid)
assert abs(rmse_numpy-rmse_torch) < 1e-5
assert pred_grid.shape == Y_grid.shape == (10201, 1)
assert tuple(X_train.shape) == (30, 2)
assert tuple(X_test.shape) == (20, 2)
print(f'Auditoria Fourier: NumPy={rmse_numpy:.6f}; PyTorch={rmse_torch:.6f}')
print('Figuras, modelos e CSVs estão em Resultados/.')
