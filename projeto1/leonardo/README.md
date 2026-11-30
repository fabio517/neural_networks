# Projeto 1: códigos do Leonardo

Códigos dos Exercícios 2 e 3 do Projeto 1 feitos por Leonardo Franco Duran De Pardo
(colega de grupo). O trabalho do Fabio continua em `projeto1/ex1` a `projeto1/ex4`.

## ex2: função peaks (Exercício 2)

- `Exercicio_2_Organizado.ipynb`: notebook sem saídas, para executar do zero.
- `Exercicio_2_Organizado_Executado.ipynb`: mesmo notebook com todas as saídas e figuras.
- `Exercicio_2_Organizado.py`: as mesmas seções como células `# %%`.
- `LEIA_PRIMEIRO_Exercicio_2.txt`: descrição das seções A a O e das correções feitas.
- `Resultados/`: figuras (PNG e PDF), tabelas (CSV/XLSX), pesos salvos (`Modelos/*.pth`)
  e análise do modelo inicial 64x64.
- `relatorio/`: relatório em LaTeX (`Exercicio_2_completo.tex`) e o PDF compilado.
  O `.tex` usa `figuras/*.pdf`; essas figuras são as mesmas de `Resultados/Figuras/`.

## ex3: MLP convencional x MLP Fourier (Exercício 3)

Função de Rastrigin 2D, 30 pontos de treino e 20 de teste em [-5, 5]².

- `Exercicio_3_Fourier_Organizado.py`: comparação entre a MLP convencional e a MLP com
  termos de Fourier.
- `Exercicio_3_Fourier_Executado.ipynb`: notebook com as saídas.
- `figuras/`: figuras em PDF usadas no relatório.

O script do Exercício 3 lê `Resultados/Tabelas/validacao_cruzada_5folds.csv` e o checkpoint
`Resultados/Modelos/Tanh_<largura>x<largura>_epoch<epocas>.pth` da etapa convencional,
que não vieram neste pacote. Sem eles, use o notebook executado para consultar os resultados.
