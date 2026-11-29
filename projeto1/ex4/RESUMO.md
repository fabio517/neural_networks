# Exercício 4 — Densidade do CO₂ perto do ponto crítico: redes em (T,P) e em (R, Θ')

> **v3:** estudo de princípios de PINN e comparação justa (T,P) × (R,Θ') na seção "v3: princípios de PINN". O modelo final v3 é a v2 + condição de contorno de Span–Wagner (λ_bc=0.1).

**Dados:** 400 pontos (malha 20×20), T ∈ [288.15, 318.15] K, P ∈ [7, 8] MPa; 300 treino / 100 teste (semente 0).
Ponto crítico: T_c = 304.1282 K, P_c = 7.3773 MPa, ρ_c = 467.6 kg/m³. Linha de saturação pela equação auxiliar de Wagner (Span & Wagner 1996):

$$\ln\frac{P_s}{P_c}=\frac{T_c}{T}\left(-7.0602\,\tau+1.9391\,\tau^{1.5}-1.6464\,\tau^{2}-3.2996\,\tau^{4}\right),\qquad \tau=1-T/T_c$$

Ela separa corretamente todos os pontos de vapor (ρ ≤ 345) dos de líquido (ρ ≥ 578).

## Coordenadas propostas

$$t=\frac{T-T_c}{15\,\mathrm{K}},\quad p=\frac{P-P_c}{0.5\,\mathrm{MPa}},\quad R=\sqrt{t^2+p^2},\quad \Theta=\operatorname{atan2}(p,t),\quad \Theta'=\big(\Theta-\Theta_s(R)\big)\bmod 2\pi$$

Aqui Θ_s(R) é o ângulo em que o círculo de raio R corta a curva de saturação (vale −101° em R→0). Por isso o corte segue a curva *exata*, e não uma reta. Com isso o salto fica em Θ' = 0 | 2π: Θ'=0⁺ é o vapor saturado e Θ'→2π⁻ é o líquido saturado. Dentro do domínio, ρ(R,Θ') é contínua.

## Funções helicoidais propostas ("escada em caracol")

$$\rho=\rho_c+a\,R^{\beta}\,G(\Theta')+\underbrace{100\,(b_1t+b_2p+b_3t^2+b_4tp+b_5p^2)}_{\text{fundo regular contínuo}}$$

- **H1 (rampa):** $G=\Theta'/\pi-1$
- **H2 (sigmoide):** com $u=-\cos(\Theta'/2)\in[-1,1]$, $s(v)=\tanh\!\big(\kappa(R)\,(v-u_0)\big)$ e $\kappa(R)=k_0R^{-\gamma}$:
  $$G=2\,\frac{s(u)-s(-1)}{s(1)-s(-1)}-1$$

Em ambas, G(0⁺) = −1 e G(2π⁻) = +1. O salto no corte vale 2aR^β, o que imita a lei de coexistência ρ_l − ρ_v ∝ (T_c − T)^β.
Ajuste de H2: a = 216 kg/m³, β = 0.095, k₀ = 11.9, γ ≈ 0, u₀ ≈ 0.

- **Híbrido (modelo final da v1):**
  $$\rho=\rho_{H2}(R,\Theta')+R^{\beta}\cdot100\cdot\mathrm{MLP}_{[32,32],\tanh}(R,\Theta')$$
  O treino é conjunto, com β **fixo = 0.326** (Ising 3D) e 1194 parâmetros. O fator R^β força ρ→ρ_c no ponto crítico em qualquer ângulo.

- **Modelo final v2:** é o mesmo híbrido, com três mudanças: entradas da MLP **(R, cos Θ', sin Θ')**, treino Adam + cosseno (6000 épocas) seguido de **L-BFGS** (500 iterações) com **penalidade de monotonia** (λ=1) via autograd, e **ensemble** (média) de 5 redes. Detalhes na seção "v2: melhorias".

## Métricas (teste, kg/m³) — `resultados.csv`

Linhas da v1 (semente 0, refeitas pelo script v2) e o modelo final v2.

| modelo | parâm. | RMSE teste | R² | RMSE (R<0.4) | % viol. monotonia | salto em T_sat (7.2 MPa) | RMSE ρ saturadas vs Span–Wagner | dispersão em R=10⁻⁴ |
|---|---|---|---|---|---|---|---|---|
| MLP (T,P) [64,64,64] tanh | 8577 | 5.00 | 0.9997 | 2.12 | 0.54 | 2 (borrado) | 140 | 2.9 |
| MLP (R,Θ') [64,64,64] tanh | 8577 | 2.18 | 0.9999 | 3.86 | 0.80 | 295 | 17.5 | **302** (descontínua em R=0) |
| Hélice H1 | 7 | 58.9 | 0.953 | 76.2 | 15.5 | 467 | 111 | 450 |
| Hélice H2 | 10 | 18.4 | 0.995 | 23.9 | 9.2 | 393 | 69 | 181 |
| Híbrido H2 + R^β·MLP (β livre) | 1195 | 2.19 | 0.9999 | 1.60 | 0.27 | 304 | 23.4 | 118 |
| Híbrido β=0.326 (final da v1) | 1194 | 2.27 | 0.9999 | 2.09 | 0.24 | 301 | 25.4 | 42 (→0) |
| v1 suavizado δ=0.03 rad | 1194 | 2.25 | 0.9999 | 2.09 | 0.10 | ≈0 (contínuo) | — | 42 |
| v2: 1 rede (semente 0) | 1226 | 1.09 | 1.0000 | 1.25 | 0.08 | 264 | 4.8 | 42 (→0) |
| **v2: ensemble de 5 redes (final)** | 5×1226 | **0.87** | 1.0000 | **1.01** | **0.014** | 264 | **5.1** | 42 (→0) |
| v2 suavizado C∞ δ=0.005 rad | 5×1226 | 0.87 | 1.0000 | 1.01 | 0.014 | contínuo (rampa de ~0.03 K) | — | 42 |

**Referência do salto (correção da v1).** A v1 estimava o salto em 7.2 MPa em ≈ 280–320 kg/m³, extrapolando linearmente os dados de cada lado. As equações auxiliares de Span & Wagner (1996) para ρ_l e ρ_v saturados dão **ρ_l − ρ_v = 597 − 342 = 255 kg/m³** em T_sat(7.2 MPa) = 303.07 K. Elas concordam com os dados vizinhos à saturação: os pontos de líquido ficam acima de ρ_l, os de vapor abaixo de ρ_v, e a diferença cresce com a distância. A extrapolação linear superestimava o salto porque ρ(T) se curva fortemente perto da saturação. A coluna "RMSE ρ saturadas" compara ρ_l(T_sat⁻) e ρ_v(T_sat⁺) previstos com essas equações em 15 pressões entre 7.0 e 7.35 MPa. Essas equações não entram no treino; servem só para avaliar.

## Observações críticas

1. **Entrada (R,Θ') coloca o salto no lugar certo.** A MLP em (T,P) "borra" o salto ao longo de cerca de 0.5 K. Ela também oscila perto dele, ao estilo Gibbs: um vale de ≈ 290 kg/m³ do lado do vapor e uma violação de ∂ρ/∂T < 0. Com Θ' medido a partir da saturação, o salto vira uma fronteira do domínio e a rede só aprende funções suaves. O salto previsto (~300 kg/m³) cai exatamente em T_sat. O RMSE de teste melhora de 5.0 para 2.2, e o erro máximo de 49 para 12–16.
2. **O ponto crítico é uma singularidade das coordenadas.** Em R = 0, todos os Θ' são o mesmo ponto físico. Uma MLP(R,Θ') pura não sabe disso: em R→0 a previsão continua variando ~300 kg/m³ com o ângulo, ou seja, a função é multivalorada no ponto crítico. O fator R^β (hélice/híbrido) corrige isso por construção.
3. **β não é identificável com estes dados.** O ponto mais próximo está em R = 0.022, e o domínio vai até R ≈ 1.6, longe do regime assintótico. O ajuste livre dá β ≈ 0.1–0.15, muito abaixo do valor universal 0.326. Fixar β = 0.326 custa só +0.1 kg/m³ de RMSE e dá um limite R→0 fisicamente coerente (dispersão ∝ R^0.326). Por isso escolhi esse modelo como final.
4. **As hélices paramétricas sozinhas são interpretáveis, mas grosseiras.** H1 tem RMSE de 59, porque a densidade não cresce linearmente com Θ': ela tem um mínimo no lado do gás (~60°) e um degrau abrupto na linha de Widom (Θ' ≈ 180°). H2 captura esse degrau com 10 parâmetros (RMSE 18). As duas funcionam melhor como "esqueleto" para a rede corrigir o resíduo do que como modelo final.
5. **Salto ou suavização para o simulador.** Termodinamicamente o salto é real. Muitos solvers (Newton, CFD) precisam, porém, de ρ contínua e de preferência C¹. A versão suavizada espalha o salto do próprio modelo numa faixa angular δ em torno da saturação:
   $$\rho_s=\rho+\tfrac{J(R)}{2}\big[\phi(\Theta'/\delta)-\phi((2\pi-\Theta')/\delta)\big],\qquad \phi=1-\tanh,\qquad J(R)=\rho(R,2\pi^-)-\rho(R,0^+)$$
   - δ = 0.03 rad deixa a função contínua e monótona, sem piorar o teste.
   - δ = 0.1 rad já distorce os pontos vizinhos (RMSE de treino de 13). A largura física da faixa (∝ R·δ) diminui perto do ponto crítico, onde J → 0.
   - Para uma fronteira de fase explícita (flash), é preferível usar a versão com salto e a equação de Wagner.
6. **Arquitetura.**
   - Redes rasas (1 camada, 16–64 neurônios) não resolvem a frente íngreme. O RMSE fica em 7–12, e em 13–22 perto do ponto crítico.
   - Com 2–4 camadas de 32–64 neurônios, o erro cai para 2–4.
   - ReLU em (T,P) gera superfícies lineares por partes e erra mais (RMSE 9.9). Em (R,Θ') a escolha da ativação pesa menos.
   - Redes grandes em (T,P) sobreajustam: o treino chega a 0.24 enquanto o teste sobe a partir de ~800 épocas.
   - Adam com lr fixo (classe ANN) produz picos periódicos na perda. O treino do híbrido usa decaimento cosseno e é estável.
7. **Limitações.** O teste tem só 10 pontos com R < 0.4, então as métricas "perto do crítico" são ruidosas. Na v1, o resultado vinha de uma única semente (na v2 são 5; ver abaixo). A extrapolação para fora de [7, 8] MPa não é confiável: a tabela Θ_s(R) usa a equação de Wagner para T ≥ 216.6 K, mas a rede nunca viu esses ângulos/raios.

## v2: melhorias

Todas as estratégias usam a **mesma divisão treino/teste da v1** (300/100, semente 0). Cada uma é treinada com **5 sementes** de inicialização, e a tabela mostra média ± desvio no teste. As escolhas foram feitas por **validação cruzada 5-fold dentro do treino**; o teste não entrou em nenhuma decisão. Resultados em `resultados_melhorias.csv` (agregado), `resultados_melhorias_sementes.csv` (por semente) e `figs/ex4_melhorias.png`.

### v1 vs v2 (teste, 100 pontos; média ± desvio em 5 sementes)

| estratégia (acumulada) | RMSE teste | RMSE R<0.4 | % viol. monotonia | RMSE ρ saturadas (S–W) | salto 7.2 MPa (ref. 255) | erro máx. |
|---|---|---|---|---|---|---|
| v1: Adam + cosseno, entradas (R,Θ') | 2.43 ± 0.43 | 2.69 ± 0.94 | 0.33 ± 0.07 | 26.6 ± 1.5 | 302 ± 4 | 14.2 |
| + refinamento L-BFGS (500 it.) | 1.59 ± 0.10 | 1.52 ± 0.41 | 0.12 ± 0.07 | 21.5 ± 2.6 | 290 ± 5 | 13.2 |
| + entradas (R, cos Θ', sin Θ') | 1.06 ± 0.13 | 1.10 ± 0.46 | 0.13 ± 0.12 | 5.7 ± 1.6 | 264 ± 1 | 6.7 |
| + penalidade de monotonia λ=1 (escolha da CV) = **v2, 1 rede** | **0.97 ± 0.11** | 1.05 ± 0.53 | **0.03 ± 0.03** | 5.4 ± 0.8 | 264 ± 1 | 6.2 |
| **v2 final: ensemble (média das 5 redes)** | **0.87** | **1.01** | **0.014** | **5.1** | 264 | 6.2 |

Ganho total: RMSE de teste de 2.43 → 0.87 (−64 %). O resultado publicado da v1 (2.27, semente 0) era uma semente favorável; a média em 5 sementes é 2.43 ± 0.43. Perto do ponto crítico, o RMSE cai de 2.7 para 1.0. As violações de monotonia caem 24× (0.33 % → 0.014 %), e o erro das densidades saturadas cai 5× (26.6 → 5.1).

### O que foi testado e o que se concluiu

1. **Várias sementes.** O desvio entre sementes da v1 é grande (±0.43, de 2.0 a 2.9). Cada melhoria abaixo também reduz essa variabilidade.
2. **Refinamento L-BFGS** (full-batch, busca de Wolfe, 500 iterações, ~1 s) depois de Adam + cosseno. Esta é a maior melhora isolada: RMSE de teste de 2.43 para 1.59 e desvio de 0.43 para 0.10. Com 300 pontos, o problema é pequeno e determinístico, que é o caso ideal do L-BFGS. Na curva de perdas, o treino cai de 0.36 para 0.23 depois que o Adam já tinha estagnado. Não houve sobreajuste: o teste melhora junto.
3. **Entradas (R, cos Θ', sin Θ').** É a maior melhora física. A correção da rede fica periódica em Θ', então ρ_rede(0⁺) = ρ_rede(2π⁻), e o salto na saturação passa a vir só da hélice: **2·a·R^β**, a lei de escala da curva de coexistência. Com (R,Θ'), a rede ajustava livremente os dois lados do corte. Ela errava as densidades saturadas em ~21 kg/m³ e o salto em +35 kg/m³ (290 contra 255). Com (cos, sin), o erro cai para ~5 kg/m³ e o salto fica em 264. O RMSE de teste também cai (1.59 → 1.06), e o erro máximo cai à metade.
   - (R^β, Θ') ajuda pouco na CV (2.43 contra 3.15 de (R,Θ')) e não melhora as densidades saturadas (25.8). Foi descartada.
4. **Física como restrição suave** (análogo à loss2/loss3 da aula de vigas). A penalidade λ·mean[relu(∂ρ/∂t)² + relu(−∂ρ/∂p)²] é calculada por **autograd** em 4000 pontos de colocação sem rótulo, sorteados no domínio. As coordenadas (R,Θ'), incluindo Θ_s(R), foram reescritas em torch diferenciável. Pontos com R < 0.02 ficam de fora, porque lá ∂ρ ∝ R^(β−1) diverge.
   - **Durante todo o Adam**, a penalidade custou caro e piorou o ajuste. Num teste exploratório com (R,Θ') e λ=1, o RMSE de teste foi a 3.6. A rede passa a lutar contra as violações grosseiras da H2 inicial (9 % da malha).
   - **Só na fase L-BFGS**, ela praticamente não custa RMSE (CV 2.19 contra 2.38 sem ela) e reduz as violações ~6× (CV: 0.12 → 0.02 %).
   - A violação restante (0.014 % no ensemble) fica em pares isolados muito perto da saturação ou do ponto crítico.
5. **Ativação GELU, largura [64,64] e peso maior perto do crítico (w = 1 + 2e^(−R/0.3)).** Pela CV, nenhuma é melhor que a (cos, sin) básica além do ruído:
   - GELU: 2.30 ± 1.18.
   - [64,64]: 5.3 ± 6.6, porque um fold divergiu; é pior e instável.
   - peso crítico: 2.15 ± 0.91. Teve o menor RMSE-CV médio, mas dentro de 1 erro-padrão das outras e com mais violações (0.17 %).
   
   Por isso não entraram no modelo final.
6. **Regra de escolha (CV).** Entre as candidatas com RMSE-CV a até 1 erro-padrão da melhor, fica a de menor % de violação de monotonia. Esse critério físico não usa rótulos. A escolhida foi **(R, cos Θ', sin Θ') + L-BFGS + monotonia λ=1**. Com λ=0.1 o resultado é praticamente igual (CV 2.16 contra 2.19; violação 0.022 contra 0.020).
   - O RMSE-CV (~2.2) é maior que o de teste (~1.0) por dois motivos. Cada fold treina com só 240 pontos. E os folds que recebem os pontos de treino mais perto da saturação ou do crítico têm erros grandes, o que dá desvio de ~1 entre folds. A ordem entre as candidatas é o que importa.
7. **Ensemble de 5 redes.** Melhora ainda mais (0.97 ± 0.11 → 0.87; violação 0.03 → 0.014 %). Também dá uma **banda de incerteza**: o desvio entre as redes, em `figs/ex4_ensemble_incerteza.png`. O desvio é < 0.3 kg/m³ quase em todo o domínio e chega a 1–10 kg/m³ só ao longo da linha de Widom acima de P_c e na saturação junto ao crítico, justamente onde faltam dados. Essa banda mede a incerteza de otimização, não o erro contra os dados. O custo é 5× mais avaliações, ainda trivial (~6000 parâmetros).
8. **Suavização para o simulador** (`resultados_suavizacao.csv`). A v2 troca a fórmula de correção da v1 por uma **mistura dos dois ramos analíticos**:
   $$\rho_s=S(\psi)\,\rho(R,2\pi+\psi)+[1-S(\psi)]\,\rho(R,\psi),\qquad S=\tfrac12[1-\tanh(\psi/\delta)]$$
   Aqui ψ é o ângulo assinado a partir da saturação, e cada ramo é o próprio modelo continuado através do corte (metaestável). Como todas as funções são analíticas, ρ_s é **C∞ por construção**.
   - **δ por critério:** o maior δ que não altera nenhum ponto de *treino* em mais de 1 kg/m³ (≈ erro do modelo). Resultado: **δ = 0.005 rad**, uma rampa de ~0.03 K em 7.2 MPa com |∂ρ/∂T| máx ≈ 4900 kg/m³/K.
   - δ = 0.01 já muda um ponto de treino em 15 kg/m³, e δ = 0.03 (valor da v1) em 82 kg/m³. Há dados a só 0.13 K da saturação, então uma faixa larga contradiz os dados. Se o solver precisar de uma rampa mais suave, o preço é esse erro local (tabela no CSV).
   - **Checagem de derivadas:** salto de ∂ρ/∂T no corte, com diferenças unilaterais em float64 e extrapolação de Richardson. Deu < 10⁻³ kg/m³/K para todos os δ, ou seja, contínuo. Com as entradas (cos, sin), até a fórmula da v1 fica C¹ (salto < 10⁻³), porque dG/dΘ' = 0 nas duas bordas e a correção é periódica. Nesse modelo a mistura de ramos não muda nada na prática; a garantia C∞ é o ganho conceitual.
9. **O que não mudou.** O comportamento em R→0 continua igual: dispersão ≈ 42 kg/m³ em R=10⁻⁴, → 0 como R^0.326, imposto pelo fator R^β com β fixo. Também continua não sendo confiável extrapolar para fora de [7,8] MPa × [288,318] K.

## v3: princípios de PINN

`python ex4_rede_R_theta.py pinn`. O protocolo é o mesmo da v2: mesma divisão 300/100, 5 sementes no teste (média ± desvio, mais o ensemble das 5 redes) e escolha por CV 5-fold **só no treino**, com a mesma regra da v2. A regra fica com a menor RMSE-CV; entre as candidatas a até 1 erro-padrão dela, escolhe a de menor % de violação de monotonia.

Cada variante muda **uma** coisa em relação à v2: a estrutura do modelo ou a perda da fase L-BFGS. As variantes que só mudam o L-BFGS partem do **mesmo Adam** (mesma semente ou fold), então a comparação entre elas é pareada.

Resultados em `resultados_pinn.csv`; figuras `ex4_pinn_estrategias`, `ex4_comparacao_justa_TP_vs_Rtheta`, `ex4_pinn_gibbs` e `ex4_pinn_diametro`. Custo: ~25 min de CPU, ou seja ~7 min com 4 núcleos livres (medido: 12 min, com a CPU dividida com outro processo).

### Perdas testadas

Notação: $\mathcal{L}_d=\frac1N\sum_i\big(\frac{\hat\rho_i-\rho_i}{100}\big)^2$ (dados). Os pontos de colocação $\{(t_j,p_j)\}$ não têm rótulo. Na saturação, $T_k\in[T_{sat}(7\,\mathrm{MPa}),\,T_c)$, com 40 pontos, e $\rho_{l,k}=\hat\rho(T_k-1\,\mathrm{mK})$, $\rho_{v,k}=\hat\rho(T_k+1\,\mathrm{mK})$. A perda total do L-BFGS é

$$\mathcal{L}=\mathcal{L}_d+\lambda\,\mathcal{L}_{mono}+\lambda_d\,\mathcal{L}_{diam}+\lambda_{bc}\,\mathcal{L}_{bc}\;(+\lambda_g\,\mathcal{L}_{g})$$

- **Estabilidade / monotonia (v2):** $\mathcal{L}_{mono}=\frac1{N_c}\sum_j\big[\mathrm{relu}(\partial_t\hat\rho/100)^2+\mathrm{relu}(-\partial_p\hat\rho/100)^2\big]$. Corresponde a $\kappa_T=\frac1\rho\frac{\partial\rho}{\partial P}>0$ e $\alpha_P=-\frac1\rho\frac{\partial\rho}{\partial T}>0$.
- **Diâmetro retilíneo (sem rótulos):** com $d_k=\frac{\rho_{l,k}+\rho_{v,k}}2-\rho_c$ e $x_k=(T_c-T_k)/15$, a inclinação ótima é $A^{\star}=\frac{\sum x_kd_k}{\sum x_k^2}$. A perda é $\mathcal{L}_{diam}=\frac1{40}\sum_k\big(\frac{d_k-A^{\star}x_k}{100}\big)^2$. Ela só exige que o diâmetro seja uma reta por $(T_c,\rho_c)$; a inclinação não é imposta.
- **"Condição de contorno" de fase (Span–Wagner):** $\mathcal{L}_{bc}=\frac12\big[\overline{(\frac{\rho_{l,k}-\rho_l^{SW}(T_k)}{100})^2}+\overline{(\frac{\rho_{v,k}-\rho_v^{SW}(T_k)}{100})^2}\big]$. **Isto é conhecimento físico externo:** são as equações auxiliares de Span & Wagner (1996), ajustadas a medições experimentais, e não dados extras do CoolProp. Também não são pontos do domínio de treino. Nesta variante, a métrica "RMSE ρ saturadas vs S–W" **deixa de ser independente**, porque o modelo foi treinado nela.
- **Gibbs ("PINN por construção"):** a rede aprende $G=g\,\rho_c/\Delta P$ e calcula $\hat\rho=\rho_c/(\partial G/\partial p)$ por autograd, com
  $$G=p+\textstyle\sum_{2\le i+j\le3,\,(i,j)\ne(0,1)} b_{ij}t^ip^j+R^{1+\beta}\,\mathrm{MLP}_{[32,32]}\big(R,\cos\Theta',\sin\Theta',\varphi(\Theta')\big)$$
  - Sem o termo linear em $p$ no polinômio, $\partial G/\partial p\to1$ em $R\to0$, então $\rho(T_c,P_c)=\rho_c$ por construção.
  - O fator $R^{1+\beta}$ dá $\partial G/\partial p\sim R^\beta$, que é a lei de escala.
  - **Modo "duro":** $\varphi=\Theta'(2\pi-\Theta')/\pi^2$. Ela vale 0 nos dois lados do corte e tem derivadas opostas, então **g é contínua na saturação ($g_l=g_v$) e só $v=\partial g/\partial P$ salta**.
  - **Modo "penalidade":** $\varphi=\Theta'/\pi-1$, com $\mathcal{L}_g=\overline{(G(T_k^-)-G(T_k^+))^2}$ no Adam e no L-BFGS.
  - A estabilidade vira $\partial^2g/\partial P^2<0$, que é a mesma $\mathcal{L}_{mono}$, agora com derivadas de 3ª ordem no treino.
- **Balanceamento:** testei três esquemas.
  - **Pesos fixos via CV:** λ ∈ {1, 10}, λ_d ∈ {0.1, 1}, λ_bc ∈ {0.1, 1}.
  - **Wang et al. (2021):** em 5 blocos de 100 iterações, $\hat\lambda=\max|\nabla_\theta\mathcal{L}_d|/\overline{|\nabla_\theta\mathcal{L}_{mono}|}$, atualizado por média móvel $\lambda\leftarrow(\lambda+\hat\lambda)/2$.
  - **Incerteza homoscedástica (Kendall et al.):** $e^{-s_d}\mathcal{L}_d+e^{-s_m}\mathcal{L}_{mono}+s_d+s_m$, com $s$ aprendidos.
- **Colocação adaptativa (RAR, Lu et al.):** depois de 250 iterações, acrescento os 1000 pontos de maior violação, escolhidos entre 20 000 candidatos, e rodo mais 250 iterações.
- **Curriculum:** $\mathcal{L}_{mono}$ entra em rampa já no Adam (0 até a época 3000, sobe até 1 na 4500) e continua no L-BFGS.

### v2 vs v3 (teste, 100 pontos; média ± desvio em 5 sementes; ensemble entre parênteses)

| estratégia | RMSE teste | RMSE R<0.4 | % viol. monot. | salto 7.2 MPa (ref. 255) | RMSE ρ sat. vs S–W | resíduo diâm. retilíneo | RMSE-CV |
|---|---|---|---|---|---|---|---|
| v2 sem física (λ=0) | 1.05 ± 0.13 (0.90) | 1.09 ± 0.46 | 0.12 ± 0.11 | 264 ± 1 | 5.7 ± 1.6 | 3.5 ± 1.7 | 2.39 ± 1.15 |
| **v2: monotonia λ=1** | **0.98 ± 0.10 (0.87)** | 1.08 ± 0.53 (1.04) | 0.033 (0.014) | 264 ± 1 | 5.5 ± 0.8 (5.1) | 3.3 ± 0.9 (2.8) | 2.16 ± 1.15 |
| monotonia λ=10 | 0.98 ± 0.10 (0.86) | 1.09 ± 0.56 | 0.033 (0.014) | 264 ± 1 | 5.5 ± 1.0 | 3.4 ± 1.0 | 2.34 ± 1.15 |
| + diâmetro retilíneo λ_d=0.1 | 1.01 ± 0.12 (0.91) | 1.21 ± 0.62 | 0.030 (0.013) | 264 ± 1 | **4.1 ± 0.4** | **0.19 ± 0.08** | 2.05 ± 1.54 |
| + diâmetro retilíneo λ_d=1 | 1.04 ± 0.16 (0.94) | 1.20 ± 0.62 | 0.028 (0.014) | 264 ± 1 | **4.1 ± 0.3** | **0.057 ± 0.02** | 2.04 ± 1.48 |
| **+ BC Span–Wagner λ_bc=0.1 = v3** | 1.04 ± 0.17 (**0.95**) | 1.14 ± 0.54 (1.10) | 0.030 (**0.012**) | **257.0 ± 0.1** | 2.05* | 0.22 ± 0.07 | **1.51 ± 0.43** |
| + BC Span–Wagner λ_bc=1 | 1.16 ± 0.21 (0.95) | 1.25 ± 0.31 | 0.031 (0.014) | 256.9 ± 0.0 | 2.00* | 0.12 ± 0.06 | 1.82 ± 0.50 |
| + colocação adaptativa (RAR) | 1.02 ± 0.23 (0.89) | 1.09 ± 0.69 | **0.013 (0.006)** | 263 ± 1 | 5.1 ± 0.9 | 3.1 ± 0.9 | 2.22 ± 0.96 |
| λ adaptativo (Wang) | 1.21 ± 0.23 (1.06) | 1.17 ± 0.53 | 0.034 (0.014) | 263 ± 1 | 5.0 ± 1.2 | 3.0 ± 1.3 | 2.62 ± 1.30 |
| λ por incerteza (Kendall) | 1.12 ± 0.07 (1.04) | 1.05 ± 0.43 | 0.034 (0.014) | 265 ± 1 | 5.9 ± 1.5 | 3.6 ± 1.6 | 2.19 ± 1.14 |
| curriculum (monotonia no Adam) | 0.99 ± 0.11 (0.89) | 0.99 ± 0.48 (0.94) | 0.029 (0.014) | 264 ± 1 | 5.6 ± 1.3 | 3.4 ± 1.3 | 2.33 ± 1.43 |
| Gibbs, g contínua por construção | 3.57 ± 0.38 (3.27) | 4.01 ± 0.78 | 1.00 (0.14) | 281 ± 7 | 13 ± 3 | 2.2 ± 1.1 | 5.12 ± 0.95 |
| Gibbs, continuidade penalizada | 3.66 ± 0.35 (3.22) | 6.7 ± 1.2 | 0.94 (0.07) | 274 ± 18 | 15 ± 2 | 6.5 ± 5.4 | 6.04 ± 2.03 |

\* treinado com a própria referência S–W, então não é métrica independente. Referência S–W: diâmetro com resíduo de 0.05 kg/m³ em relação à reta e inclinação de 1.56 kg/m³/K. Inclinação prevista (média das sementes): v2 1.08; com diâmetro 1.72–1.77; com BC 1.56–1.60.

Em todos os modelos polares, ρ(T_c,P_c) = ρ_c **exatamente**, por construção (fator R^β). Também em todos o expoente efetivo do salto ao longo da saturação é 0.317–0.319. A dispersão em R=10⁻⁴ é de 42 kg/m³ e → 0 como R^β.

### Comparação justa (pendente da v2): o ganho vem das coordenadas ou do protocolo?

Todas as redes abaixo usam o **mesmo protocolo v2**: Adam+cos 6000 épocas → L-BFGS 500, 5 sementes, ensemble, com e sem monotonia λ=1. Figura `ex4_comparacao_justa_TP_vs_Rtheta.png`.

| modelo | RMSE teste | (ens.) | RMSE R<0.4 | % viol. | salto 7.2 MPa | RMSE ρ sat. | ρ(T_c,P_c) − ρ_c |
|---|---|---|---|---|---|---|---|
| MLP(T,P) [64,64,64] | 2.54 ± 0.96 | 1.88 | 2.02 ± 0.75 | 0.36 | 2 (borrado) | 139 | −7 ± 8 |
| MLP(T,P) [64,64,64] + monot. | 2.49 ± 0.84 | 1.55 | 0.97 ± 0.34 | 0.010 | 3 (borrado) | 136 | −16 ± 20 |
| MLP(T,P) [32,32] | 5.25 ± 2.9 | 1.79 | 6.4 ± 4.8 | 0.65 | 2 | 141 | −4 ± 34 |
| MLP(T,P) [32,32] + monot. | 2.55 ± 1.7 | 1.96 | 0.92 ± 0.54 | 0.043 | 3 | 137 | +22 ± 25 |
| H2 + R^β·MLP(t,p) | 3.52 ± 1.3 | 3.03 | 4.6 ± 1.5 | 0.60 | 272 ± 11 | 17 | 0 |
| H2 + R^β·MLP(t,p) + monot. | 2.33 ± 0.32 | 2.00 | 5.3 ± 1.0 | 0.17 | 266 ± 4 | 13 | 0 |
| v2: H2 + R^β·MLP(R,cosΘ',sinΘ') | 1.05 ± 0.13 | 0.90 | 1.09 ± 0.46 | 0.12 | 264 ± 1 | 5.7 | 0 |
| v2 + monot. | **0.98 ± 0.10** | **0.87** | 1.08 ± 0.53 | 0.033 | 264 ± 1 | 5.5 | 0 |

**Conclusão da comparação justa.**
1. **O protocolo explica boa parte do ganho da v1 para a v2.** Com L-BFGS e 5 sementes, a MLP(T,P) cai de 5.0 (v1, só Adam) para 2.5 ± 0.9, e o ensemble para 1.55–1.9.
2. **As coordenadas (R, cos Θ', sin Θ') ainda valem ~2.5× em RMSE global** (0.98 contra 2.5) e 1.8× no ensemble (0.87 contra 1.55). Elas também cortam o desvio entre sementes por ~8× (0.10 contra 0.84).
3. **Perto do crítico (R<0.4, só 10 pontos de teste), a MLP(T,P) com monotonia empata** (0.97 contra 1.08). O ganho das coordenadas não está no RMSE perto do crítico.
4. **O ganho decisivo das coordenadas está na física:**
   - A MLP(T,P) **não tem salto**: ~3 kg/m³ em vez de 255, porque borra a transição.
   - Ela erra as densidades saturadas em ~136 kg/m³ e o ρ crítico em ±20 kg/m³.
   - O diâmetro dela não é reta (resíduo de 20 kg/m³).
5. **O esqueleto H2 sozinho com MLP cartesiana (H2 + R^β·MLP(t,p)) é pior que as duas outras opções** (2.3; R<0.4 = 5.3). O ingrediente essencial é a correção **periódica em Θ'**, que é o que faz o salto ficar 2aR^β, e não apenas o esqueleto polar.

### O que se concluiu (inclusive o que não melhora)

1. **Gibbs ("PINN por construção") é viável e treinável, mas pior.** A rede de Gibbs treina bem com autograd de 2ª e 3ª ordem; custa ~2× mais por treino.
   - Resultado: RMSE de 3.6 ± 0.4, violação de ~1 % e salto de 281.
   - Mantém a continuidade de g: 0.08 J/kg no modo duro, contra 8 J/kg no modo penalidade.
   - **Motivo teórico para não ajudar:** com apenas dados de ρ e a linha de saturação fixada (Wagner), a condição $g_l=g_v$ **não restringe ρ**. Para qualquer campo v(T,P) suave no domínio cortado existe um g contínuo, obtido integrando v ao longo das isotermas e atravessando o corte. A continuidade de g só determina o salto de entropia pela equação de Clapeyron, $\Delta s=\Delta v\,dP_s/dT$, que está fora dos dados.
   - As relações de Maxwell valem por construção, mas também não restringem ρ isoladamente. A única condição de estabilidade que envolve só ρ é $\partial^2 g/\partial P^2<0$ ($\kappa_T>0$), que a v2 já impõe.
   - O que se perde: o esqueleto helicoidal H2 (que dá o degrau da linha de Widom) não tem primitiva em P, e a rede precisa aprender a função pela derivada.
   - **Vale como ferramenta se houver dados calóricos** (c_p, h, s), porque então a mesma g ajustaria todas as propriedades de forma consistente.
2. **As restrições do ponto crítico já são estruturais na v2.**
   - ρ(T_c,P_c)=ρ_c exato.
   - $\partial\rho/\partial P\sim R^{\beta-1}\to\infty$, ou seja $(\partial P/\partial\rho)_T\to0$.
   - $\rho_l-\rho_v=2aR^\beta$, com expoente efetivo medido de 0.318.
   - Não há o que penalizar. O que faltava era o **diâmetro retilíneo**: na v2 ele tem um "cotovelo" espúrio de ~5 kg/m³ perto de T_c, porque o termo $R^\beta\,\mathrm{MLP}(R,1,0)$ não se cancela (ver `ex4_pinn_diametro.png`).
3. **A perda de diâmetro (sem rótulos) funciona.** O resíduo cai de 3.3 para 0.06–0.19 kg/m³, perto dos 0.05 de S–W. O erro das ρ saturadas (independente aqui) cai de 5.5 para 4.1, e a inclinação fica perto da de S–W (1.7 contra 1.56). O custo em RMSE é ~0.03–0.06, dentro do ruído. **É a melhor estratégia que não usa nenhuma informação externa.**
4. **BC de Span–Wagner** (conhecimento externo, com peso pequeno λ_bc=0.1):
   - Salto de 257.0 (ref. 255; v2 dava 264).
   - ρ saturadas com erro de 2 kg/m³, mas essa métrica deixa de ser independente.
   - Diâmetro quase reto.
   - **Melhor RMSE-CV** (1.51 ± 0.43 contra 2.16 ± 1.15). Nos folds sem pontos de treino junto à saturação, a "condição de contorno" supre a informação que falta, e por isso o desvio entre folds cai 2.7×.
   - **No teste, o RMSE não melhora:** 1.04 ± 0.17 contra 0.98 ± 0.10, e ensemble 0.95 contra 0.87, uma diferença dentro do ruído e um pouco pior. Com os 300 pontos completos, os dados já resolvem a saturação.
   - λ_bc=1 piora o RMSE (1.16), porque a referência auxiliar e os dados CoolProp não são perfeitamente coerentes no nível de ~1 kg/m³.
5. **RAR** reduz a violação de monotonia à metade (0.033 → 0.013 %; ensemble 0.014 → 0.006 %) sem mudar o RMSE (1.02 ± 0.23). É o melhor resultado para κ_T > 0.
6. **λ fixo 1 ou 10 dá o mesmo resultado** (a penalidade de desigualdade fica ~0 nos dois casos).
7. **Os pesos adaptativos não ajudam.**
   - Wang et al.: quando a violação é quase zero, $\overline{|\nabla\mathcal{L}_{mono}|}\to0$ e λ explode para 5 000–9 000, o que piora o ajuste (1.21).
   - Kendall: λ efetivo de 1.7–3.8, com RMSE de 1.12.
   - Os dois esquemas foram pensados para resíduos de EDP que não zeram. Para penalidades de desigualdade (relu), que **podem** zerar, eles são mal condicionados.
8. **Curriculum** (monotonia já no Adam, em rampa): igual à v2 no RMSE (0.99) e um pouco melhor no R<0.4 (0.99 contra 1.08, dentro do ruído), com o dobro do custo. Na v2, a física imposta durante todo o Adam tinha sido prejudicial. A rampa a partir da metade elimina o prejuízo, mas não traz ganho.

**Modelo final v3:** ensemble de 5 redes "v2 + BC Span–Wagner λ_bc=0.1", escolhido pela regra de CV da v2 (era a única dentro de 1 erro-padrão da melhor).
- **Ganho medido no teste:** só físico, sem ganho de RMSE.
  - Salto: 264 → **257** (ref. 255).
  - Diâmetro retilíneo: 2.8 → 0.20 kg/m³.
  - Violação: 0.014 → 0.012 %.
  - RMSE: 0.87 → 0.95, empate dentro do ruído.
- **Alternativa sem informação externa:** se o uso de S–W no treino não for aceitável, a melhor opção é "v2 + diâmetro retilíneo λ_d=0.1"; a combinação com RAR não foi testada na rodada final. Ela dá RMSE de 1.01 ± 0.12, ρ saturadas com erro de 4.1 (independente) e diâmetro com resíduo de 0.19, mas não corrige o salto (264).
- **A v2 continua sendo o melhor modelo em RMSE puro.** A física extra melhora a coerência termodinâmica, não o ajuste aos 100 pontos de teste.
- **Limitação da figura:** em `ex4_pinn_diametro.png`, painel log-log do salto, os pontos com T_c − T ≲ 0.01 K achatam por artefato da avaliação a ±1 mK de T_sat.

## Arquivos

- `ex4_visualizacao.py` — figuras dos dados e funções de coordenadas (~3 s; igual à v1)
- `ex4_rede_R_theta.py` — modelos v1 + estudo de melhorias v2 + modelo final v2 (~3.3 min com 4 processos de 1 thread; ≈ 11 min de CPU no total; `EX4_PROC=1` roda serial); com o argumento `pinn`, o estudo v3 (~25 min de CPU, ~7 min com 4 núcleos)
- `resultados.csv` — métricas por modelo (v1 e v2)
- `resultados_arquiteturas.csv` — varredura de arquiteturas (v1)
- `resultados_melhorias.csv` — estratégias: teste (média/desvio em 5 sementes), ensemble e CV 5-fold
- `resultados_melhorias_sementes.csv` — métricas por estratégia × semente
- `resultados_pinn.csv` — v3: estratégias PINN e comparação justa (teste: média/desvio em 5 sementes; ensembles; CV 5-fold)
- `resultados_suavizacao.csv` — varredura de δ da suavização (critério e checagem de derivadas)
- `figs/` (dpi 200):
  - dados: `ex4_dados_superficie3d`, `ex4_dados_contorno_TP`, `ex4_dados_cortes`, `ex4_dados_R_theta`, `ex4_dados_polar`
  - hélices: `ex4_helices_vs_dados`, `ex4_helices_superficie3d`
  - previsões (agora com o v2): `ex4_superficies_previstas_3d`, `ex4_gradiente_malha_fina`, `ex4_mapas_erro`, `ex4_cortes_previstos`, `ex4_ponto_critico`
  - treino e comparação: `ex4_perdas_treino_teste`, `ex4_metricas_modelos`, `ex4_arquiteturas`
  - **novas (v3):** `ex4_pinn_estrategias` (barras média ± desvio, teste e CV), `ex4_comparacao_justa_TP_vs_Rtheta`, `ex4_pinn_gibbs` (g(T,P) aprendida), `ex4_pinn_diametro` (ρ_l, ρ_v, diâmetro retilíneo e lei de escala na saturação)
  - **novas (v2):** `ex4_melhorias` (barras média ± desvio: teste e CV), `ex4_ensemble_incerteza` (banda ±2σ do ensemble em cortes e mapa do desvio)
