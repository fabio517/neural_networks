# Exercício 3 — Rastrigin (30 treino / 20 teste, [-5,5]²)

**Arquitetura final:** 2→64→64→1, Tanh, Adam lr=3e-3, 5000 épocas, weight decay 1e-4 (4417 parâmetros). Semente de dados 7, de rede 0.

**Métricas (ex3_rastrigin.py):** RMSE treino 0,20 | teste 15,5 | malha densa 15,5 | R² na malha −0,04.
Linhas de base na malha: prever a média constante = 15,2 (desvio-padrão de y); prever só a parábola x1²+x2² = 10,05 (ignora as oscilações). Ou seja, a rede com 30 pontos **não é melhor que um chute constante** e é pior que a parábola.

## Observações
1. **Subamostragem:** cos(πx) tem período 2, logo 5 períodos por eixo (≈10 meias-oscilações; ~25 vales no plano) e apenas 30 pontos (~1 por vale; ≤3 pontos perto de qualquer corte x2=0). A rede ajusta os 30 pontos (RMSE treino 0,2) mas produz uma superfície suave que não tem relação com os vales reais (figura ex3_superficies.png, erro máx. ≈45 nos cantos).
2. **Overfitting extremo:** perda de treino ~1e-4, teste ~0,7 (normalizada); RMSE teste ≈ 75x o de treino.
3. **Arquitetura não resolve (grade 3x3x3, 2 sementes):** RMSE na malha de 14,6 a 21,4, em torno da linha de base de 15,2. ReLU/Tanh de largura ≥64 e 2–3 camadas ficam em ≈15; redes rasas e SiLU são piores (extrapolam mal). As diferenças entre as melhores não são significativas. Weight decay (0 a 1e-2) também não muda nada (≈15–16).
4. **EXTRA (fora do enunciado), Tanh 128x3, 4000 épocas:** RMSE na malha: N=30→15,3; N=200→6,0; N=1000→1,15; N=4000→0,30. O corte em x2=0 (ex3_arq_corte.png) mostra que com 200 pontos já aparecem os vales principais e, com 1000, a oscilação é recuperada. Conclusão: o limite é a densidade de amostragem (critério tipo Nyquist: precisa de várias amostras por período em cada eixo, e o custo cresce com a dimensão), não a capacidade da rede.
5. **Erro de teste e generalização:** o RMSE de teste (20 pontos) concorda com o da malha densa (15,5 vs 15,5), validando-o como estimativa; mas ambos refletem falta de dados, não escolha de hiperparâmetros.
6. Nota: com N=1000–4000 o RMSE de treino (~0,25–1,1) fica acima do de N=30, pois a rede deixa de decorar: baixo erro de treino nos 30 pontos era sinal de overfitting, não de qualidade.

## v2: melhorias

Estudo: `python ex3/ex3_arquiteturas.py melhorias` (~3,5 min) -> `resultados_melhorias.csv`, `figs/ex3_melhorias.png`. Mesmos dados (semente 7). Média ± desvio sobre 5 sementes (ensembles: 3 grupos de 5). CV 5-fold só no treino. Baselines na malha: constante 15,2; parábola 10,05.

| Estratégia | Tipo | RMSE teste | RMSE malha |
|---|---|---|---|
| v1 (Tanh 64x2, Adam 5000 ép.) | base | 15,9 ± 0,4 | 15,3 ± 0,3 |
| lr cosseno | genérica | 16,1 ± 0,5 | 15,5 ± 0,3 |
| cosseno + L-BFGS | genérica | 16,1 ± 0,8 | 15,8 ± 0,5 |
| + weight decay 1e-2 | genérica | 28,5 ± 7,8 | 26,2 ± 7,2 |
| ensemble 5 | genérica | 15,5 ± 0,2 | 14,9 ± 0,2 |
| CV 5-fold (128x2, wd 1e-4) + ensemble 5 | genérica | 15,1 ± 0,03 | 14,8 ± 0,07 |
| híbrido: parábola + rede | conhecimento | 17,1 ± 0,9 | 15,9 ± 1,4 |
| features x, sin/cos(πx), sem parábola | conhecimento | 9,9 ± 1,6 | 9,0 ± 1,1 |
| parábola + Fourier, ω por CV (=π) | conhecimento | 0,18 ± 0,05 | 0,20 ± 0,08 |
| **parábola + Fourier, ω por CV, ensemble 5 (v2 final)** | conhecimento | **0,12 ± 0,04** | **0,12 ± 0,05** |
| parábola + Fourier com ω=π dado (oráculo) | conhecimento | 0,18 ± 0,05 | 0,20 ± 0,08 |

Execução principal (`ex3_rastrigin.py`): teste 0,164 | malha 0,176 | R² 0,9999 (v1: 15,5 | 15,5 | -0,04).

Conclusões honestas:
1. **Nenhuma estratégia genérica melhora de forma relevante** (15,3 -> 14,8 no melhor caso, ~3%): L-BFGS, cosseno, CV e ensemble só reduzem a variância; weight decay forte piora muito. Com 30 pontos e ~25 vales, o problema é de dados (subamostragem), não de otimização.
2. **Só o conhecimento da forma resolve:** y = x1²+x2² + rede(sin πx, cos πx). Escolher ω por CV entre {0,5π…2π} no treino identificou ω=π (erro de validação 0,21 contra >4,7 para os outros), então a periodicidade é "descoberta" pela CV, mas a **parábola e a família de features seno/cosseno são conhecimento prévio** da função. Nesse modelo a rede só precisa aprender uma combinação linear de 4 features; é praticamente um ajuste paramétrico, não uma demonstração de que uma MLP genérica aprende Rastrigin com 30 pontos.
3. Híbrido só com parábola (sem features periódicas) **não ajuda** (15,9); só incluir features Fourier sem a parábola ajuda parcialmente (9,0). O ganho vem da combinação.
4. Se a forma não fosse conhecida, a conclusão da v1 permanece: não há como superar o chute constante com 30 pontos.

## v3: princípios de PINN

Estudo: `python ex3/ex3_arquiteturas.py pinn` (~5 min) -> `resultados_pinn.csv`, `figs/ex3_pinn.png`. 5 sementes (ensemble: 3 de 5); lambda por CV 5-fold no treino (grade 1e-2, 1, 100); 250 pontos de colocação; 2000 épocas + L-BFGS 150. Linhas de base na malha: constante 15,2; parábola 10,05.

**EDP verificada:** Δy = 4 + 10π²(cos πx1 + cos πx2) e 10(cos πx1 + cos πx2) = |x|² − y, logo **Δy + π²y = 4 + π²|x|²** (tipo Helmholtz com fonte conhecida). Impô-la equivale a conhecer a função (π e a parábola). Mas a EDP sozinha admite soluções homogêneas (cos π x1, ondas planas de número de onda π...), então 30 dados não a fixam.

| Estratégia | Tipo | RMSE teste | RMSE malha |
|---|---|---|---|
| v1 genérica Tanh 64x2 | ref | 16,3 ± 0,9 | 16,0 ± 0,8 |
| v2 parábola+Fourier (rede única) | ref | 0,22 ± 0,05 | 0,23 ± 0,08 |
| v2 final (+ ens. 5) | ref | 0,15 ± 0,04 | 0,16 ± 0,04 |
| separabilidade ∂²y/∂x1∂x2 = 0 (colocação) | fraca | 15,5 ± 4,2 | 14,1 ± 2,9 |
| paridade + troca brandas | fraca | 11,1 ± 2,3 | 10,5 ± 1,2 |
| separabilidade + paridade/troca | fraca | 9,8 ± 1,4 | 9,2 ± 0,9 |
| par + troca x1<->x2 (dura) | estrutural | 3,4 ± 1,6 | 3,4 ± 1,6 |
| aditiva f(x1)+f(x2) (dura) | estrutural | 6,4 ± 0,3 | 6,6 ± 0,4 |
| aditiva com f par (dura) | estrutural | 3,9 ± 0,4 | 4,0 ± 0,4 |
| EDP Helmholtz (colocação) | forte | 11,0 ± 1,5 | 10,7 ± 0,4 |
| EDP + par/troca duras | forte | 0,39 ± 0,35 | 0,57 ± 0,43 |

Conclusões honestas:
1. **Separabilidade como perda branda não ajuda** (14,1, ~ chute constante): a rede com 30 pontos pesa pouco a penalidade (CV escolheu o maior λ e quase nada mudou). Já **imposta de forma dura** (y = f(x1)+f(x2), não exige conhecer f) cai para 6,6 (4,0 com f par), melhor que constante (15,2) e parábola (10,05), mas muito aquém dos 0,16 da v2: a MLP 1-D ainda sofre com ~5 períodos e poucos pontos. Com paridade + troca duras, 3,4 (grande variância). Conhecimento fraco e genérico melhora, mas não resolve.
2. Paridade/troca brandas (por autograd/colocação) dão ganho pequeno (~10); versões duras são bem melhores que as brandas.
3. A EDP forte sozinha dá ~10,7 (≈ parábola: a rede aprende a solução particular mas não a parte homogênea cos); somada às simetrias duras chega a 0,57 ± 0,43 — ainda pior que o modelo paramétrico v2 (0,16), que já embute parábola e ω = π. O CV com 30 pontos é ruidoso nesta tarefa.
4. Nenhuma estratégia PINN supera a v2; `ex3_rastrigin.py` **não foi alterado**. Sem conhecer a função, separabilidade + simetrias duras são o melhor resultado genérico (3-4 vs. 15,2 do chute constante).
