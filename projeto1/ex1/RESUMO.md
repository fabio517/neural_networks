# Exercício 1 — Aproximação de y = x³

**Arquitetura final:** 1 entrada → ocultas [32, 32] com SiLU → 1 saída linear (1.153 parâmetros). Adam, lr 1e-3, 5.000 épocas, MSE, dados padronizados. Dados: 10 pontos de treino e 5 de teste, com x ~ U[-4, 4] e sem ruído (semente 0).

**Métricas (execução principal, semente 0):**

| Métrica | Valor |
|---|---|
| RMSE treino | 0,084 |
| RMSE teste | 0,099 (R² = 1,000) |
| RMSE em [-6, 6] | 15,26 |
| RMSE só na extrapolação (\|x\| > 4) | 26,37 |

**Observações sobre o estudo de arquitetura** (média de 3 sementes, 3.000 épocas, `resultados_arquiteturas.csv`):

1. **Largura:** [8] subajusta (RMSE treino 5,8). Passar de [32] para [128] reduz o erro de treino de 0,87 para 0,44 e o de teste de 1,40 para 0,87, com ganho pequeno na extrapolação (25,5 → 20,1).
2. **Profundidade:** é o eixo mais eficaz. [32, 32, 32] reduz o RMSE de teste de 0,25 para 0,13 e o da extrapolação de 17,1 para 13,5, ao custo de quase o dobro de parâmetros (2.209 contra 1.153).
3. **Ativação:** ReLU ajusta bem o treino (0,21), mas generaliza mal no teste (1,16) porque produz aproximação linear por partes. Tanh satura fora de [-4, 4] e achata a curva (RMSE em [-6, 6] de 33,5). SiLU é suave e cresce na extrapolação, por isso foi escolhida.
4. **Extrapolação:** nenhuma arquitetura extrapola bem uma cúbica. Todas as redes subestimam |y| para |x| > 4, porque a extrapolação de uma MLP tende a ser aproximadamente linear. O RMSE em [-6, 6] (13 a 38) é dominado por essa região, e o erro no intervalo de treino é menor em uma ordem de grandeza.
5. **Ressalva:** o baseline [32, 32] com 3.000 épocas (RMSE de teste médio 0,25) é pior que a execução principal com 5.000 épocas (0,099), o que mostra variância entre sementes e sensibilidade ao número de épocas. Comparações entre configurações devem usar o mesmo critério de treino.

**Arquivos:** `ex1/ex1_cubica.py`, `ex1/ex1_arquiteturas.py`, `ex1/resultados_arquiteturas.csv`, `ex1/figs/ex1_ajuste.png`, `ex1/figs/ex1_perda.png`, `ex1/figs/ex1_estudo_arquitetura.png`, `ex1/RESUMO.md`.

## v2: melhorias

Estudo: `python ex1/ex1_arquiteturas.py melhorias` (~4 min, 1 thread) -> `resultados_melhorias.csv`, `figs/ex1_melhorias.png`. Mesmos dados/sementes da v1. Média ± desvio sobre 5 sementes de inicialização (estratégias com ensemble: 3 ensembles de 5 redes). Seleção de hiperparâmetros por leave-one-out **só no treino** (o teste nunca é usado).

| Estratégia | Tipo | RMSE teste | RMSE [-6,6] |
|---|---|---|---|
| v1 (Adam 1e-3, 5000 ép., SiLU 32x2) | base | 0,103 ± 0,023 | 15,4 ± 1,3 |
| lr cosseno (3e-3) | genérica | 0,195 ± 0,055 | 16,5 ± 1,2 |
| cosseno + L-BFGS | genérica | 0,030 ± 0,024 | 6,7 ± 3,0 |
| + weight decay 1e-3 | genérica | 0,058 ± 0,032 | 7,7 ± 4,0 |
| cos+L-BFGS, 10000 ép. | genérica | 0,048 ± 0,028 | 10,1 ± 3,2 |
| cos+L-BFGS + CV LOO (escolheu 32x3, wd 0) | genérica | 0,023 ± 0,011 | 6,2 ± 2,4 |
| ensemble 5 (cos+L-BFGS) | genérica | 0,032 ± 0,012 | 7,6 ± 2,1 |
| ensemble 5 + CV LOO | genérica | 0,032 ± 0,009 | 6,9 ± 0,9 |
| simetria ímpar | conhecimento | 0,036 ± 0,066 | 3,0 ± 4,1 |
| ímpar + CV LOO (32x3) | conhecimento | 0,013 ± 0,007 | 2,7 ± 0,7 |
| **ímpar + CV + ensemble 5 (v2 final)** | conhecimento | **0,014 ± 0,003** | **2,9 ± 0,2** |

Execução principal (`ex1_cubica.py`, ensemble de 5, SiLU 32x3 ímpar): RMSE treino 0,005 | teste 0,013 | [-6,6] 2,67 | só extrapolação 4,62 (v1: 0,099 | 15,3 | 26,4).

Conclusões honestas:
1. **Genéricas:** L-BFGS full-batch é o ganho claro (teste 0,10 -> 0,03; [-6,6] 15 -> 6-7). O cosseno sozinho **piora** (0,195) porque o lr final minúsculo para de refinar; só funciona com L-BFGS depois. Mais épocas e weight decay **não ajudam** (pioram a extrapolação). O ensemble reduz a variância entre sementes (desvio de teste 0,024 -> 0,009), mas não o viés: a extrapolação continua subestimando (~7).
2. **LOO** escolheu a rede mais profunda (32x3), coerente com a v1; o critério mede interpolação, não extrapolação, então não "enxerga" o ganho da simetria nem o problema fora de [-4,4].
3. **Com conhecimento:** impor y(x)=g(x)-g(-x) (x³ é ímpar) cortou o erro em [-6,6] pela metade em relação às genéricas (~7 -> ~2,9) e dá o melhor teste. Isso **usa conhecimento da função** (paridade); a rede continua feed-forward. Ganho final vs v1: teste ~7x menor, [-6,6] ~5x menor.
4. Ressalva: a banda do ensemble (±2 desvios) é estreita e **não cobre o erro de extrapolação** (as redes erram juntas, viés comum); ela subestima a incerteza real.

## v3: princípios de PINN

Estudo: `python ex1/ex1_arquiteturas.py pinn` (~3,5 min, Pool de 4 processos x 1 thread) -> `resultados_pinn.csv`, `figs/ex1_pinn.png`, `figs/ex1_pinn_extrapolacao.png`. Mesmos dados/sementes da v2; 5 sementes (v2 final: 3 ensembles de 5). Termos de resíduo por autograd em 50 pontos de colocação sem rótulo em [-6,6], somados à perda de dados; peso lambda escolhido por CV 5-fold **só no treino** (grade 1e-2, 1, 100). Implementação: `ANNPinn` em `comum.py` (acréscimo retrocompatível).

**Honestidade sobre o que é "física" aqui:** não há fenômeno físico; impor x·y' − 3y = 0 (Euler, homogeneidade de grau 3) ou y''' = 6 **é dizer à rede que a função é x³** (a EDO + 1 dado determina a função). Não é aprendizado a partir de dados; é conhecimento prévio da função, mais forte até que a simetria ímpar da v2. Já "restrições fracas" (suavidade, grau polinomial) não identificam a função, mas ainda assumem uma classe.

| Estratégia | Tipo | RMSE teste | RMSE [-6,6] |
|---|---|---|---|
| v1 genérica (cos+LBFGS 32x3) | ref | 0,023 ± 0,011 | 6,2 ± 2,4 |
| v2 ímpar, rede única | ref | 0,013 ± 0,007 | 2,7 ± 0,7 |
| v2 final (ímpar + ensemble 5) | ref | 0,014 ± 0,003 | 2,9 ± 0,2 |
| y'' penalizada (Tikhonov, genérica) | fraca | 0,79 ± 0,01 | 24,7 ± 0,2 |
| y'''' = 0 (grau polinomial <= 3) | fraca | 0,010 ± 0,012 | 0,21 ± 0,16 |
| y''' = 6 | forte | 0,0001 | 0,0002 |
| Euler x y' − 3y = 0 | forte | 0,005 ± 0,003 | 0,007 ± 0,003 |
| Euler, colocação só em [-4,4] | forte | 0,003 ± 0,002 | 1,48 ± 0,67 |
| Euler + y''' = 6 | forte | 0,002 ± 0,001 | 0,004 ± 0,002 |
| Euler + ímpar | forte | 0,005 ± 0,002 | 0,012 ± 0,008 |

Conclusões:
1. As EDOs fortes zeram a extrapolação (2,9 -> 0,004-0,01, ~300-1000x melhor que a v2) — mas só porque a função é dada. A colocação **precisa cobrir** a região de extrapolação: com pontos só em [-4,4] o erro em [-6,6] volta a ~1,5 (como a v2): a rede não "descobre" a lei fora de onde ela é cobrada.
2. Fraca genérica (penalizar curvatura) **piora muito** (24,7): puxa a rede para uma reta, o oposto de uma cúbica. Fraca "y''''=0" ajuda muito (0,21), mas equivale a declarar "polinômio de grau <= 3"; é restrição de classe, não genérica. É sensível ao nº de épocas de treino (numa execução-piloto com 2000 épocas, o erro em [-6,6] foi 1,3 ± 1,2; com 3000 + L-BFGS 300, 0,21 ± 0,16).
3. O CV mede interpolação e escolheu lambdas razoáveis; não vê extrapolação.
4. Os scripts principais (`ex1_cubica.py`) **não foram alterados**: continuam v2 (conhecimento = simetria ímpar). Se o aluno aceitar "a EDO é dada", a melhor estratégia é Euler (ou y'''=6) + dados; deve-se declarar isso explicitamente.
