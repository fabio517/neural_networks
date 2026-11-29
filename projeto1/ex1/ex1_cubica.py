"""
ex1_cubica.py -- Exercício 1: aproximação de y = x^3 com uma rede feed-forward.

Objetivo
    Treinar uma MLP (rede feed-forward totalmente conectada) para aprender a
    função cúbica y = x^3 a partir de poucos pontos, medir a generalização em
    pontos de teste não vistos e observar o comportamento da rede fora do
    intervalo de treino (extrapolação, x em [-6, 6] com treino em [-4, 4]).

Dados
    * Treino: 10 pares (x, x^3), com x ~ U[-4, 4].
    * Teste:   5 pares (x, x^3), com x ~ U[-4, 4], sorteados independentemente.
    * Sem ruído: y é exato, então o erro medido é só o erro de aproximação.
    * Semente fixa (SEMENTE) para os dados e para a inicialização da rede.

VERSÃO 2 (modelo final): ensemble de 5 redes SiLU [32,32,32], cada uma com
    Adam (lr 3e-3, cosseno, 3000 épocas) + refinamento L-BFGS (300 iterações) e
    simetria ímpar imposta y(x)=g(x)-g(-x) (usa conhecimento de que x^3 é ímpar;
    continua sendo uma rede feed-forward). A banda sombreada é ±2 desvios entre
    os 5 membros. Comparação com a v1 e com outras estratégias: ex1_arquiteturas.py melhorias.

Arquitetura (v1, para referência)
    1 entrada -> ocultas [32, 32] com ativação SiLU -> 1 saída linear.
    Motivo: ativação suave (sem platô como a Tanh e sem "quinas" como a ReLU,
    que produziriam uma aproximação linear por partes) e tamanho suficiente
    para a cúbica. A comparação com outras configurações está em
    ex1_arquiteturas.py.

Treinamento
    Adam full-batch, taxa de aprendizado 1e-3, 5000 épocas, perda MSE.
    Os dados são padronizados internamente (z-score) pela classe ANN.

Saídas (em ex1/figs/, com dpi 200)
    * ex1_ajuste.png : pontos de treino e teste, x^3 original, previsão da rede
                       em [-6, 6], com a região de extrapolação sombreada.
    * ex1_perda.png  : evolução da perda de treino e de teste (escala log).

Como rodar
    python ex1/ex1_cubica.py
    (pode ser chamado de qualquer pasta; o caminho é resolvido pelo próprio script)
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")  # gera PNG sem janela gráfica
import matplotlib.pyplot as plt
import torch.nn as nn

# Importa comum.py, que fica na pasta pai de ex1/ (projeto1/)
PASTA_EX = os.path.dirname(os.path.abspath(__file__))
PASTA_PAI = os.path.dirname(PASTA_EX)
sys.path.insert(0, PASTA_PAI)
from comum import ANNv2, Ensemble, count_parameters, rmse, r2, set_seed  # noqa: E402
import torch
torch.set_num_threads(1)

# ----------------------------------------------------------------- parâmetros
SEMENTE = 0
N_TREINO, N_TESTE = 10, 5
INTERVALO_DADOS = (-4.0, 4.0)     # faixa dos dados de treino e teste
INTERVALO_PLOT = (-6.0, 6.0)      # faixa usada para avaliar a extrapolação
HIDDEN = [32, 32, 32]          # escolhida por leave-one-out (ver ex1_arquiteturas.py melhorias)
N_ENSEMBLE = 5
ATIVACAO = nn.SiLU
EPOCHS = 3000
LR = 3e-3                      # com agendamento cosseno
LBFGS_ITERS = 300              # refinamento full-batch
DPI = 200
PASTA_FIGS = os.path.join(PASTA_EX, "figs")


def f(x):
    """Função original que a rede deve aprender."""
    return x ** 3


def gerar_dados(rng):
    """Sorteia os pares de treino e de teste com o gerador rng."""
    x_tr = rng.uniform(*INTERVALO_DADOS, N_TREINO)
    x_te = rng.uniform(*INTERVALO_DADOS, N_TESTE)
    return x_tr, f(x_tr), x_te, f(x_te)


def sombrear_extrapolacao(ax):
    """Sombreia as regiões de x fora do intervalo de treino."""
    lo, hi = INTERVALO_DADOS
    ax.axvspan(INTERVALO_PLOT[0], lo, color="orange", alpha=0.15,
               label="região de extrapolação")
    ax.axvspan(hi, INTERVALO_PLOT[1], color="orange", alpha=0.15)


def grafico_ajuste(x_tr, y_tr, x_te, y_te, x_plot, y_pred, caminho, y_std=None):
    """Pontos de treino/teste, x^3 original e previsão da rede em [-6, 6]."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sombrear_extrapolacao(ax)
    ax.plot(x_plot, f(x_plot), "k--", lw=1.5, label=r"original: $y = x^3$")
    ax.plot(x_plot, y_pred, color="tab:blue", lw=2.2, label="previsão (média do ensemble)")
    if y_std is not None:
        ax.fill_between(x_plot, y_pred - 2 * y_std, y_pred + 2 * y_std, color="tab:blue",
                        alpha=0.25, label="±2 desvios entre redes")
    ax.scatter(x_tr, y_tr, color="tab:green", s=45, zorder=3,
               label=f"treino ({len(x_tr)} pontos)")
    ax.scatter(x_te, y_te, color="tab:red", marker="^", s=55, zorder=3,
               label=f"teste ({len(x_te)} pontos)")
    ax.set_xlim(*INTERVALO_PLOT)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Ajuste da rede a $y = x^3$ (extrapolação sombreada)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(caminho, dpi=DPI)
    plt.close(fig)


def grafico_perda(modelo, caminho):
    """Evolução das perdas de treino e de teste com as épocas (escala log)."""
    epocas = np.arange(1, len(modelo.loss_history) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(epocas, modelo.loss_history, color="tab:green", label="perda de treino")
    ax.semilogy(epocas, modelo.test_loss_history, color="tab:red", label="perda de teste")
    ax.set_xlabel("época")
    ax.set_ylabel("MSE (escala normalizada, log)")
    ax.set_title("Evolução da perda (membro 0; último ponto = após L-BFGS)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(caminho, dpi=DPI)
    plt.close(fig)


def main():
    os.makedirs(PASTA_FIGS, exist_ok=True)
    set_seed(SEMENTE)
    rng = np.random.default_rng(SEMENTE)
    x_tr, y_tr, x_te, y_te = gerar_dados(rng)

    membros = []
    for k in range(N_ENSEMBLE):
        set_seed(SEMENTE + k)
        m = ANNv2(1, HIDDEN, 1, ATIVACAO, epochs=EPOCHS, lr=LR, sched="cos",
                  lbfgs_iters=LBFGS_ITERS, odd=True)
        print(f"Treinando membro {k}: 1 -> {HIDDEN} -> 1 ({ATIVACAO.__name__}), "
              f"{count_parameters(m)} parâmetros")
        m.fit(x_tr, y_tr, x_te, y_te, verbose=False)
        membros.append(m)
    modelo = membros[0]                  # para o gráfico de perda
    ens = Ensemble(membros)

    pred_tr, pred_te = ens.predict(x_tr), ens.predict(x_te)
    x_plot = np.linspace(*INTERVALO_PLOT, 801)
    y_pred, y_std = (a.ravel() for a in ens.predict_std(x_plot))
    fora = np.abs(x_plot) > INTERVALO_DADOS[1]
    print("\nMétricas do ensemble (unidades físicas):")
    print(f"  RMSE treino          : {rmse(pred_tr, y_tr):.4f}")
    print(f"  RMSE teste           : {rmse(pred_te, y_te):.4f}  (R2 = {r2(y_te, pred_te):.4f})")
    print(f"  RMSE em [-6, 6]      : {rmse(y_pred, f(x_plot)):.4f}")
    print(f"  RMSE só extrapolação : {rmse(y_pred[fora], f(x_plot[fora])):.4f}")
    print(f"  Perda final membro 0 (norm.): treino {modelo.loss_history[-1]:.3e}, "
          f"teste {modelo.test_loss_history[-1]:.3e}")

    grafico_ajuste(x_tr, y_tr, x_te, y_te, x_plot, y_pred,
                   os.path.join(PASTA_FIGS, "ex1_ajuste.png"), y_std=y_std)
    grafico_perda(modelo, os.path.join(PASTA_FIGS, "ex1_perda.png"))
    print(f"\nFiguras salvas em: {PASTA_FIGS}")


if __name__ == "__main__":
    main()
