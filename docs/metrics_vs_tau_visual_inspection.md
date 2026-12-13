# Inspeção visual de `metrics_vs_tau`

A publicação foi conferida com o fixture coberto usado pelos testes da CLI, sem
ler ou alterar `Results/` e sem executar simulação. O fixture foi criado em
`/tmp/metrics-vs-tau-review/covered` e contém nove cenários, dois pares de
realização e a janela inclusiva `1.751–2.000`.

## Verificação

1. A CLI somente-leitura gerou temporariamente `metrics_vs_tau.pdf` e
   `metrics_vs_tau.png` no fixture.
2. O PDF foi renderizado na largura de inclusão de 16 cm, equivalente a 1.890
   px a 300 dpi, com a primeira página renderizada em 1.890 × 1.423 px.
3. A página renderizada foi inspecionada visualmente nesse tamanho.

A renderização mostrou uma página única sem cortes. Os quatro painéis têm
margens, rótulos e marcas de `5%`, `10%`, `20%` e `30%` legíveis. Os rótulos
em português e a conversão da participação máxima para porcentagem aparecem
sem sobreposição. A legenda comum inferior informa a janela, o `R` efetivo,
a convenção média ± 1 EP e a interpretação em tempo finito. O detalhe de
`q` das transações tem escala identificada, marca a referência `q=0` no painel
principal e não encobre seus próprios rótulos ou a legenda.

A renderização foi feita em área temporária e os arquivos em `Results/`, os
NPZ, as tabelas e qualquer figura da rodada real permaneceram inalterados.
