# Projeto 1, exercício 4 — históricos de treino da apresentação

`../treinar_historicos.py` refaz os testes com semente 0 (históricos para as curvas de convergência).
`../treinar_historicos_sementes.py` repete os mesmos treinos com 5 sementes (0..4) e grava aqui:

* `historicos_sementes.npz`: chaves `<teste>__s<k>__treino|teste` (+ `__n_adam`, `__termo_*`); hélices só com s0 (determinísticas);
* `resumo_sementes.csv`: RMSE final de treino/teste (kg/m³), média, desvio, mín., máx. por teste;
* `historicos_sementes_finais.csv`: uma linha por treino.

    cd projeto1 && CUDA_VISIBLE_DEVICES= python ex4/treinar_historicos_sementes.py   # 10 processos, ~3 min no i9-12900
