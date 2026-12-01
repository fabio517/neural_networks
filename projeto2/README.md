# Projeto 2 — PINN inversa para Buckley-Leverett

Estimar a razão de viscosidades **M = μw/μo** (valor verdadeiro M* = 0,5) da equação

    S_t + f(S; M)_x = 0,   f(S; M) = S² / (S² + M (1−S)²),   x ∈ [0,1], t ∈ [0; 0,6]
    S(x,0) = 0,  S(0,t) = 1

a partir de observações ruidosas de S(x,t), com uma PINN em PyTorch.

## Começo rápido

Testado com Python 3.13 e PyTorch 2.15 no Linux (CPU e GPU NVIDIA).

    git clone https://github.com/fabio517/neural_networks.git
    cd neural_networks/projeto2
    python -m venv .venv                       # opcional
    source .venv/bin/activate                  # Windows: .venv\Scripts\activate
    pip install -r requirements.txt            # torch, numpy, scipy, pandas, matplotlib
    python exemplo_rapido.py                   # um treino curto, ~1 min em CPU

O `exemplo_rapido.py` gera 200 medidas ruidosas (σ = 0,01), treina a PINN com 3000 épocas e imprime
o M estimado. Saída esperada (≈35 s em CPU, o valor exato varia um pouco com a máquina):

    dispositivo: cpu; treinando (3000 épocas, M0 = 1,0)...
    M estimado = 0.522 (verdadeiro 0,5; erro 4.5%) em 34 s

Se isso funcionar, a instalação está pronta para os estudos completos abaixo.
**Todos os comandos deste README são rodados de dentro da pasta `projeto2/`.**

O `pip install -r requirements.txt` instala o PyTorch padrão do PyPI. Para GPU NVIDIA, se quiser uma
versão específica de CUDA, siga as instruções de https://pytorch.org/get-started/locally/.

## Arquivos

| arquivo | conteúdo |
|---|---|
| `buckley.py` | fluxo f, f', solução analítica (Welge) e numérica (Godunov/upwind, nx=400), amostragem com ruído |
| `pinn.py` | classe `PINN` (MLP (x,t)→S, saída sigmoide, parâmetro treinável log M) e `treinar(...)` |
| `exemplo_rapido.py` | um único treino curto, para conferir a instalação |
| `experimentos.py` | todos os estudos, CSVs em `resultados/`, figuras `figs/p2_*` |
| `figura_3d.py` | superfície S(x,t) em 3D (lê `resultados/p2_campo_base.npz`) |
| `figuras_didaticas.py` | figuras explicativas do relatório (Welge, malha, arquitetura, fluxograma) |
| `apresentacao/` | testes para contornar o ruído alto (perda robusta, 1000 medidas, peso das medidas) |
| `bench/bench_dispositivo.py` | tempo de um treino em CPU x GPU |
| `estilo.py` | estilo visual comum das figuras |
| `relatorio/` | relatório em LaTeX (`main.tex`, `main.pdf`), usa as figuras de `figs/` |

## Reprodução

Os CSVs e as figuras já estão no repositório; só é preciso rodar de novo para reproduzir os números.

    python experimentos.py --rapido          # modo do relatório: 6000 épocas, 2 sementes (3 no ruído); ~18 min em CPU de 4 núcleos
    python experimentos.py                   # completo: 12000 épocas, 5 sementes (máquina potente / GPU)
    python experimentos.py --estudo ruido eps --sementes 5 --epocas 10000
    python experimentos.py --estudo figuras  # só refaz as figuras a partir dos CSVs

Opções: `--estudo {ruido,eps,arq,ativ,coloc,obs,peso,todos,figuras}` (vários permitidos),
`--sementes N`, `--epocas N`, `--procs N` (padrão: 4 processos de 1 thread na CPU, 1 na GPU), `--rapido`.

Dispositivo: GPU (`cuda`) é escolhida automaticamente se disponível; para forçar, use
`PINN_DEVICE=cpu python experimentos.py ...` (veja também [Problemas comuns](#problemas-comuns)).
Em GPU os treinos rodam em sequência. Teste rápido do módulo: `python buckley.py`.

### Testes de ruído (pasta `apresentacao/`)

Tentativas de contornar o ruído alto (σ = 0,05 e 0,10, 12000 épocas): peso das medidas (×100, ×10, ×1),
1000 medidas, perda robusta |erro| e perda robusta + 1000 medidas. Detalhes em `apresentacao/README.md`.

    CUDA_VISIBLE_DEVICES= PINN_DEVICE=cpu python apresentacao/testes_ruido_5sementes.py   # 5 sementes, 60 treinos, 12 processos (~27 min no i9-12900)
    python apresentacao/testes_ruido.py                                                    # versão original, 3 sementes
    python apresentacao/figura_ruido_contorno.py                                           # figuras p2_ruido_contorno*

Variáveis opcionais do `testes_ruido_5sementes.py`: `N_SEMENTES` (padrão 5) e `N_PROCS` (padrão 12).
Saídas em `apresentacao/resultados/`.

### Figuras, em ordem

Cada passo lê o que o anterior gravou; todas as figuras vão para `figs/` (PDF e PNG).

1. `python experimentos.py ...` (qualquer modo acima): gera os CSVs, `resultados/p2_campo_base.npz` e as figuras dos estudos.
2. `python figura_3d.py`: superfície 3D (precisa do `p2_campo_base.npz` do passo 1).
3. `python figuras_didaticas.py`: figuras explicativas (independe dos treinos).
4. `python apresentacao/testes_ruido_5sementes.py` e depois `python apresentacao/figura_ruido_contorno.py`.
5. Relatório: `cd relatorio && pdflatex main.tex` (duas vezes, para as referências).

Como os resultados já vêm no repositório, os passos 2, 3 e a figura do passo 4 rodam sozinhos em segundos.

## Desenho final da PINN (padrões de `pinn.treinar`)

* Rede: entradas (x,t) normalizadas para [−1,1], 4 camadas ocultas × 32 neurônios, tanh, saída sigmoide; Xavier.
* Parâmetro físico: log M (M0 = 1,0, longe de M* = 0,5), lr próprio 3e−3.
* Perda: 100·MSE(dados) + 1·MSE(resíduo) + MSE(CI) + MSE(CC).
* Resíduo: r = S_t + f'(S;M) S_x − ε S_xx, com ε = 0,0025, ponderado por 1/(1+λ|S_x|), λ = 10
  (reduz o peso dos pontos sobre o choque). 2000 pontos de colocação em t ≥ 0,05 (evita o canto
  singular (0,0)), reamostrados a cada 200 épocas.
* Treino: 1500 épocas de aquecimento só com dados/CI/CC (M congelado) + Adam (lr 1e−3,
  decaimento exponencial até 1e−4), 6000 épocas no total, batch completo.

### Calibração (o que foi tentado, σ = 0,01, 200 observações, semente 0)

| variação | M estimado |
|---|---|
| desenho inicial (w_d=1, aquecimento 500, ε=0,005) | 0,12 (falha: rede abandona os dados) |
| w_d = 100, aquecimento 1500 | 0,58 |
| + decaimento do lr, ε = 0,0025 | 0,55–0,56 |
| + colocação em t ≥ 0,05 | 0,535 |
| + ponderação do choque λ = 10 | 0,522 |
| idem com ε = 0 (forma hiperbólica pura) | 0,498 |
| rede 4×64 | 0,571 (mais lenta, sem ganho) |

## Saídas

`resultados/p2_<estudo>.csv` (uma linha por treino: M estimado, erro relativo, tempo, perdas finais,
RMSE do campo), `p2_resumo.csv` (média ± desvio por configuração), `p2_historico.csv` (M e perdas
por época, estudo de ruído), `p2_campo_base.npz` (campo previsto do caso base).

## Principais resultados (modo completo, 12000 épocas, erro relativo em M, média de 5 sementes)

* Caso base (numérica, σ=0,01, 200 obs.): 3,8 ± 3,0 %.
* Ruído (dados numéricos): σ=0 → 4,1 %; 0,01 → 3,8 %; 0,05 → 22 %; 0,10 → 56 % (falha).
  Com dados analíticos: 4,4 / 6,2 / 15 / 48 %. Mínimos quadrados + solver: < 1 % (dados numéricos), 3–4 % (analíticos), em 0,2–0,3 s.
* ε = 0 sem ponderação: 23 % (falha, choque); com λ = 10: 5,2 %. ε = 0,005 já enviesa M (+12 %); ε = 0,01: 14–22 %.
* Arquitetura, ativação, nº de colocação e w_r ∈ [0,01; 10]: todos 3–6 % (SiLU a pior, 6,1 %; ReLU 3,3 %).
* 50 observações: 14 % (falha); 200: 3,8 %; 1000: 6,3 %.
* Rodado em CPU com `CUDA_VISIBLE_DEVICES= PINN_DEVICE=cpu python experimentos.py --procs 20` (1h48 em 24 núcleos).
  Tempo isolado de um treino de 12000 épocas (caso base): 85 s (1 thread de CPU), 77 s (8 threads), 49 s (RTX 3060);
  com rede 6×64 ou 8000 pontos de colocação: ~290 / ~160 / ~50–60 s (`bench/bench_dispositivo.py`, `resultados/p2_bench_dispositivo.csv`).
  Máquina: i9-12900 (16 núcleos, 24 threads), RTX 3060 12 GB, 62 GB RAM, Ubuntu 24.04, PyTorch 2.15 (CUDA 13.2).

## Principais resultados (modo `--rapido`, erro relativo em M, média de 2–3 sementes)

* Ruído (dados numéricos): σ=0 → 2,9 %; 0,01 → 4,2 %; 0,05 → 26 %; 0,10 → 63 % (falha).
  Com dados analíticos: 5,2 / 4,7 / 25 / 30 %. Mínimos quadrados + solver: < 1 % (com dados numéricos), ~4 % com analíticos (erro de modelo), em 0,1 s.
* ε = 0 sem ponderação: 27 % (falha clássica, choque); com λ = 10: 3,5 %. ε grande (0,01) enviesa M (+22 %).
* Arquitetura, ativação (tanh/sin/SiLU/ReLU), nº de colocação e w_r ∈ [0,01; 10]: todos 1,5–4 %.
  A ReLU **não** falhou aqui porque, com ε pequeno e o resíduo ponderado, o termo S_xx pesa pouco.
* 50 observações: 20 % (falha); 200: 2,4 %; 1000: 5,7 %.
* Tempo por treino: ~50 s (4×32, 6000 épocas, 1 thread de CPU).

## Problemas comuns

* **"Cannot re-initialize CUDA in forked subprocess"**: acontece ao rodar na CPU com vários processos numa máquina
  com GPU (`PINN_DEVICE=cpu` sozinho não basta no torch 2.15). Esconda a GPU também:
  `CUDA_VISIBLE_DEVICES= PINN_DEVICE=cpu python experimentos.py --procs 8`.
  No Windows (PowerShell): `$env:CUDA_VISIBLE_DEVICES=""; $env:PINN_DEVICE="cpu"; python experimentos.py`.
* **`FileNotFoundError: resultados/p2_campo_base.npz`**: o `figura_3d.py` usa caminho relativo; rode de dentro de
  `projeto2/` (o arquivo já vem no repositório e é refeito pelo `experimentos.py`).
* **Treinos lentos na CPU**: cada processo usa 1 thread; ajuste `--procs` ao número de núcleos. Para um teste curto,
  use `--sementes 1 --epocas 3000` ou o `exemplo_rapido.py`.
