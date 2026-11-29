# Exercício 2 — Peaks (20 treino / 10 teste, [-3,3]²)

**Arquitetura final:** 2→32→32→1, Tanh, Adam lr=3e-3, 5000 épocas, weight decay 1e-4 (1185 parâmetros). Semente de dados 42, de rede 0.

**Métricas (ex2_peaks.py):** RMSE treino 0,013 | teste 1,38 | malha densa 1,23 | R² na malha 0,57 (y varia de ≈ −6,5 a 8).

## Observações
1. **Overfitting claro:** a perda de treino cai a ~1e-5 enquanto a de teste estaciona em ~0,5 (normalizada) e sobe levemente. Treino quase perfeito, erro de teste ~100x maior.
2. **Subamostragem:** o pico principal (x≈0, y≈1,6, altura ≈8) não tem nenhum ponto de treino vizinho; a rede o subestima muito (erro máx. 5,5 exatamente ali). Sem dado na região, nenhuma arquitetura o recupera.
3. **Arquitetura (grade 3 larguras × 3 profundidades × 3 ativações, 2 sementes):** RMSE na malha fica entre 1,4 e 3,3 em todas as configurações; diferenças entre as melhores (Tanh 8x2, 128x3, ReLU 128x3, ≈1,4–1,5) estão dentro do ruído de semente/dados. Rede muito pequena (8x1) subajusta (treino 0,14–0,32) e tem pior generalização; aumentar além de 32x2 não ajuda.
4. **Ativação:** Tanh foi, em média, a mais estável; SiLU teve os piores casos (extrapolações exageradas nos cantos); ReLU gera superfícies lineares por partes (facetas visíveis nos contornos).
5. **Weight decay (0 a 1e-2):** não resolve — RMSE na malha 1,5–1,8. Regularização não substitui dados.
6. **EXTRA (fora do enunciado):** com mais pontos (Tanh 32x2) o RMSE na malha cai: 20→1,55; 50→1,32; 100→0,26; 400→0,054. Com 100+ pontos a rede recupera os picos; o gargalo é a quantidade de dados, não a arquitetura.
7. Observação metodológica: o RMSE de teste com 10 pontos é muito ruidoso; por isso reportamos também o RMSE na malha densa (usa a função verdadeira, só para diagnóstico).

## v2: melhorias

Estudo: `python ex2/ex2_arquiteturas.py melhorias` (~2 min) -> `resultados_melhorias.csv`, `figs/ex2_melhorias.png`. Mesmos dados (semente 42). Média ± desvio sobre 5 sementes (ensembles: 3 grupos de 5 redes). CV 5-fold apenas no treino.

| Estratégia | Tipo | RMSE teste | RMSE malha |
|---|---|---|---|
| v1 (Tanh 32x2, Adam 5000 ép.) | base | 1,84 ± 0,48 | 1,65 ± 0,27 |
| lr cosseno | genérica | 1,79 ± 0,54 | 1,61 ± 0,29 |
| cosseno + L-BFGS | genérica | 1,79 ± 0,54 | 1,63 ± 0,29 |
| + weight decay 1e-3 | genérica | 1,95 ± 0,74 | 1,81 ± 0,34 |
| ensemble 5 (Tanh) | genérica | 1,40 ± 0,17 | 1,38 ± 0,10 |
| CV 5-fold (escolheu Tanh 16x2) | genérica | 2,02 ± 0,61 | 1,85 ± 0,36 |
| envelope gaussiano (σ=2) | conhecimento | 1,49 ± 0,18 | 1,45 ± 0,18 |
| ativação gaussiana 32x2 | conhecimento | 1,32 ± 0,09 | 1,22 ± 0,03 |
| **ensemble 5, ativação gaussiana (v2 final)** | conhecimento | **1,37 ± 0,09** | **1,20 ± 0,04** |

Execução principal (`ex2_peaks.py`): teste 1,27 | malha 1,16 | R² malha 0,62. Nota: o 1,23 da v1 era a semente 0 (favorável); a média da v1 sobre sementes é 1,65.

Conclusões honestas:
1. O ganho genérico real é o **ensemble** (malha 1,65 -> 1,38, desvio cai de 0,27 para 0,10). Cosseno e L-BFGS não mudam nada (o erro é de generalização, não de otimização; treino já ~0). Weight decay maior piora.
2. **CV 5-fold com 20 pontos é ruidosa:** escolheu a rede menor (Tanh 16x2), que na malha foi pior (1,85). Registrado como não-melhoria.
3. A ativação gaussiana (peaks é soma de gaussianas x polinômio) dá ~1,2 e variância mínima; usa conhecimento da forma (e a CV não a escolheria: preferiu Tanh). O envelope gaussiano ajuda pouco (1,45).
4. Limite: o pico em x≈0, x2≈1,6 continua sem dado; erro máx. ~5. A banda de incerteza (painel 4 de `ex2_superficies.png`) é maior nas regiões sem pontos, mas não no pico principal (as redes concordam no erro). Ganho final ~27% na malha; o gargalo permanece o nº de pontos.

## v3: princípios de PINN

Estudo: `python ex2/ex2_arquiteturas.py pinn` (~2,5 min) -> `resultados_pinn.csv`, `figs/ex2_pinn.png`. 5 sementes (ensembles: 3 de 5), lambda por CV 5-fold no treino (grade 1e-3, 1e-1, 10; CV ruidosa com 20 pontos).

**A peaks não satisfaz nenhuma EDP simples e não tem simetria** (nem par/ímpar, nem troca x1<->x2), então não há PINN "forte" nem consistência de simetria a testar. Só restrições fracas/qualitativas, em pontos de colocação sem rótulo: (a) y -> 0 longe da origem (condição de contorno em anel 4,5 <= |x|inf <= 7, fora do domínio; conhecimento qualitativo: a função é gaussiana x polinômio); (b) y ≈ 0 na borda do domínio (aproximação: |peaks| <~ 0,3 ali; é um viés conhecido); (c) Laplaciano e |grad y|² como suavidade genérica.

| Estratégia | RMSE teste | RMSE malha |
|---|---|---|
| v1 genérica Tanh 32x2 | 1,79 ± 0,54 | 1,63 ± 0,29 |
| v2 gaussiana (rede única) | 1,32 ± 0,09 | 1,22 ± 0,03 |
| v2 final (gaussiana + ens. 5) | 1,37 ± 0,09 | 1,20 ± 0,04 |
| Tanh + decaimento (anel) | 1,40 ± 0,12 | 1,31 ± 0,07 |
| Tanh + Laplaciano | 1,48 ± 0,27 | 1,50 ± 0,31 |
| Tanh + decaimento + Laplaciano | 2,12 ± 0,38 | 1,96 ± 0,18 |
| Gauss + decaimento (anel) | 1,23 ± 0,08 | 1,11 ± 0,07 |
| Gauss + y≈0 na borda | 1,16 ± 0,08 | 1,00 ± 0,07 |
| Gauss + Laplaciano | 1,27 ± 0,11 | 1,27 ± 0,06 |
| Gauss + |grad y|² | 1,39 ± 0,10 | 1,39 ± 0,05 |
| Gauss + decaimento + Laplaciano | 1,42 ± 0,09 | 1,45 ± 0,15 |
| Gauss + decaimento + ensemble 5 | 1,26 ± 0,07 | 1,10 ± 0,04 |

Conclusões honestas: (1) o decaimento no infinito/borda dá ganho **modesto mas consistente** (~10% sobre a v2: 1,20 -> 1,10; com borda, 1,00 numa rede única; cerca de 20% sobre a v1 em Tanh), dentro de poucos desvios. (2) Regularização de Laplaciano/gradiente (suavidade genérica) é neutra ou piora, e combinar termos piora (λ escolhido por CV ruidosa). (3) O gargalo continua sendo o pico sem dados. (4) A borda y≈0 é uma aproximação (valores até 0,3); testada no mesmo conjunto de sementes, então é comparação exploratória, não "descoberta". O `ex2_peaks.py` principal **não foi alterado** (continua v2); o decaimento em anel + ensemble seria a candidata caso se queira adotar uma restrição qualitativa.
