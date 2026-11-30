# Projeto 2 — testes de ruído da apresentação

Tentativas de contornar o ruído alto (σ = 0,05 e 0,10, dados numéricos, 12000 épocas):
peso das medidas (×100, ×10, ×1), 1000 medidas, perda robusta |erro| e perda robusta + 1000 medidas.
`M_4000` é o M estimado na época 4000 (parar cedo).

    CUDA_VISIBLE_DEVICES= PINN_DEVICE=cpu python apresentacao/testes_ruido_5sementes.py   # 5 sementes, 12 processos (~27 min)
    python apresentacao/testes_ruido.py                                                    # versão original, 3 sementes

Saídas em `resultados/`: `ruido_testes_bruto_5sementes.json` (um registro por treino, com a trajetória de M
a cada 50 épocas) e `ruido_testes_resumo_5sementes.csv` (média, desvio e mediana do erro em M por configuração).
Rodado em 2026-11-30 no i9-12900 (60 treinos, 27 min).
