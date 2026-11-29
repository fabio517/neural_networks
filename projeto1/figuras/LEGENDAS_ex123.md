# Figuras Ex. 1–3 (geradas por figuras/figuras_ex123.py, em figs/*.pdf)

Notas gerais: barras de estratégias = média ± desvio sobre 5 sementes (ou 3 ensembles de 5). Mapas/superfícies = execução principal (semente 0), por isso RMSE pode diferir da barra (ex.: Ex3 final 0,18 no mapa vs 0,12 na barra). v1 do Ex2 (1,23) era semente 0 favorável; média v1 = 1,65.

## Ex. 1
- ex1_ajuste (larg. total): (a) x³ verdadeira, v1 (cinza), final (azul, banda ±2σ do ensemble), treino/teste, extrapolação |x|>4 sombreada; (b) erro absoluto (log) vs x. RMSE em [−6,6]: v1 15,3 → final 2,67; só extrapolação 26,4 → 4,62. Banda estreita não cobre o erro.
- ex1_perda (meia): treino (cheio)/teste (tracejado) do membro 0 do final e v1 (cinza). Só as 3000 épocas Adam na curva; L-BFGS marcado com triângulo.
- ex1_estrategias (total): (a) RMSE teste, (b) RMSE [−6,6]; grupos v1 / genéricas / conhecimento da forma / PINN. v1 0,103 e 15,4; melhor genérica (cos+L-BFGS+CV) 0,023 e 6,22; final 0,014 e 2,87; Euler 0,0047 e 0,0068; y'''=6 9,8e-5 e 2,2e-4; Tikhonov y'' 0,79 (barra cortada) e 24,7; y''''=0 0,211; Euler colocação só em [−4,4] 1,48.
- ex1_arquitetura (total): pontos média±desvio. Largura [8] 5,21/38,3; [32] 1,40/25,5; [128] 0,869/20,1. Profundidade [32,32] 0,250/17,1; [32,32,32] 0,134/13,5. Ativação ReLU 1,16/35,3; Tanh 0,212/33,5; SiLU 0,250/17,1 (teste / [−6,6]).

## Ex. 2 (peaks)
- ex2_superficies (total): verdadeira + treino(20)/teste(10) | v1 | final; colorbar comum.
- ex2_erro (4,5 in): |erro| v1 | final; RMSE malha 1,23 / 1,16; erro máx 5,5 / 5,0 no pico sem dados.
- ex2_3d: verdadeira em arame cinza, final azul translúcido, pontos.
- ex2_perda (meia): v1 treino ~1e-5, teste ~0,5.
- ex2_npontos (3,5 in, log-log): arquitetura v1 vs N=20,50,100,400 → 1,55; 1,32; 0,26; 0,054. Final com N=20: 1,20.
- ex2_estrategias (total): teste/malha: v1 1,84/1,65; ensemble 1,40/1,38; final (gaussiana+ens5) 1,37/1,20; melhor PINN fraca (gauss + y≈0 na borda) 1,16/1,00; CV 5-fold 16×2 2,02/1,85 (pior).
- ex2_arquitetura (total): heatmaps ReLU/Tanh/SiLU largura×profundidade, RMSE malha 1,4–3,3; melhores ReLU 128×3 1,42, Tanh 128×3 1,46; SiLU pior; 1 camada pior. (CSV com uma linha por configuração; RESUMO fala em média de 2 sementes.)

## Ex. 3 (Rastrigin)
- ex3_superficies (total): verdadeira + treino(30)/teste(20) | v1 | final.
- ex3_erro (4,5 in): v1 RMSE 15,49 (máx 45,3); final 0,18 (máx 0,7).
- ex3_3d; ex3_perda (perda do final normalizada após subtrair parábola, não comparável à v1).
- ex3_npontos: MLP genérica Tanh 128×3 vs N=30,200,1000,4000 → 15,34; 6,05; 1,15; 0,30; constante 15,2; final com 30 pontos 0,12.
- ex3_estrategias: v1 15,9/15,3; genéricas 14,8–16; wd 1e-2 26,2; final (parábola+Fourier+ens5) 0,118/0,122; melhor física sem conhecer f (par+troca dura) 3,37/3,36; EDP + par/troca dura 0,389/0,573; referências constante 15,2 e parábola 10,05.
- ex3_arquitetura: faixa 14,6–21,4; melhor ReLU 128×3 14,6; pior Tanh 16×1 21,4; nenhum claramente abaixo da constante.
- ex3_corte: y(x1, x2=0): verdadeira, v1 (suave), final (coincide).
