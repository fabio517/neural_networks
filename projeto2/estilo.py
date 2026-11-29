"""
estilo.py -- Estilo visual único para todas as figuras do relatório final.

Uso:
    from estilo import aplicar_estilo, CORES, salvar, cmap_seq, cmap_erro
    aplicar_estilo()
    ...
    salvar(fig, "ex1_ajuste")      # grava figs/ex1_ajuste.pdf e .png

Regras:
  * Paleta categórica em ORDEM FIXA (nunca ciclada). Cada entidade tem cor própria
    e a mantém em todas as figuras (ex.: "dados/verdadeira" sempre cinza-escuro,
    "v1" sempre cinza, "final" sempre azul).
  * Magnitudes: mapa sequencial de um matiz (cmap_seq); erro absoluto: cmap_erro.
  * Uma escala de eixo y por gráfico (nunca eixo duplo).
  * Linhas 1,8 pt, marcadores >= 5 pt, grade discreta, sem moldura superior/direita.
"""
import os
import matplotlib as mpl
import matplotlib.pyplot as plt

# Paleta categórica validada (ordem fixa)
PALETA = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#6250d6", "#e34948"]

# Papéis semânticos (sempre os mesmos em todo o relatório)
CORES = {
    "verdadeira": "#2b2b2b",   # função verdadeira / dados CoolProp
    "treino":     "#2b2b2b",   # pontos de treino (preto, marcador cheio)
    "teste":      "#e34948",   # pontos de teste (vermelho, marcador vazado)
    "v1":         "#9a9893",   # versão 1 (cinza)
    "final":      "#2a78d6",   # modelo final (azul)
    "alternativa":"#eb6834",   # modelo alternativo / baseline (laranja)
    "fisica":     "#1baf7a",   # variante com restrição física (aqua)
    "extra":      "#6250d6",   # experimento extra (violeta)
    "regiao":     "#f3efe6",   # sombreamento de extrapolação
}

cmap_seq = "viridis"     # magnitude (perceptualmente uniforme, 1 sequência)
cmap_erro = "magma_r"    # erro absoluto (claro = pequeno, escuro = grande)

TEXTO = "#0b0b0b"
TEXTO2 = "#52514e"
GRADE = "#e4e2dc"


def aplicar_estilo():
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.labelcolor": TEXTO,
        "axes.edgecolor": TEXTO2,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=PALETA),
        "grid.color": GRADE,
        "grid.linewidth": 0.6,
        "xtick.color": TEXTO2,
        "ytick.color": TEXTO2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
        "lines.markersize": 5,
        "mathtext.fontset": "dejavusans",
        "figure.constrained_layout.use": True,
    })


# Larguras padrão (polegadas) para A4 com margens do relatório
LARG_TOTAL = 6.3
LARG_MEIA = 3.1


def salvar(fig, nome, pasta=None):
    """Salva em PDF (vetorial, para o LaTeX) e PNG (pré-visualização)."""
    pasta = pasta or os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
    os.makedirs(pasta, exist_ok=True)
    fig.savefig(os.path.join(pasta, nome + ".pdf"))
    fig.savefig(os.path.join(pasta, nome + ".png"), dpi=200)
    plt.close(fig)
