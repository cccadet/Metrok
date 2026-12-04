# Vale um paper? (avaliação em 2026-12-04)

## O que tem cara de contribuição

- **Retorno separado, aprendido por sincronia:** o caminho de volta não copia os pesos de ida. Os
  satélites aprendem de quem escutar só por oscilação.
- **Escuta esparsa:** escutar só 1/4 ou 1/8 dos neurônios de cima quase não custou acurácia na rede
  pequena (58–61%, contra 57,6% do backprop).
- **Custo:** na rede larga (256-512-1024), com escuta 1/8, cada época ficou ~30% mais rápida (49 s
  contra ~70 s), com ~10% menos memória que o backprop. Poucos métodos sem backprop ficam abaixo
  dele em tempo e memória ao mesmo tempo.

## O que falta para ser convincente

1. **Acurácia na rede larga:** ~~hoje fica em ~40% contra 56% do backprop~~. Atualização: com a
   escuta da densa por solo e passo decaindo, 68,2% contra 61,5% do backprop com o mesmo esquema
   (1 seed). Com 3 seeds: 68,3 ± 0,2% contra 61,4 ± 0,8%. Não é regularização (os satélites chegam
   a 99% no treino, o backprop a 81–88%). Falta a ablação: o ganho vem da volta esparsa em blocos,
   da oscilação ou dos satélites?
2. **Seeds:** feito na rede larga (3 seeds). Falta nas outras tabelas que entrarem no texto.
3. **Comparações justas** (o controle de ganho e limiar mostrou como é fácil enganar a si mesmo):
   - baselines: feedback alignment, espelho de pesos (Akrout 2019), DFA e backprop, todos com os
     mesmos parâmetros por neurônio;
   - responder com honestidade se é "só um espelho de pesos com outro nome". Hoje a resposta é "em
     parte". A escuta da camada densa por solo, em termos de conta, é quase ler os pesos aos poucos,
     e isso precisa ser dito.
4. **Escala:** pelo menos a etapa 3 do plano (ResNet-18 no CIFAR-10). O ideal seria algo maior.
5. **O que é original:** separar a ideia nova (oscilação, satélites, escuta esparsa por
   proximidade) do que veio de métodos conhecidos (Adam, f'(z), consolidação a cada lote).

## Onde caberia

- **Antes de escalar:** um workshop de aprendizado bioplausível ou de hardware neuromórfico
  (NeurIPS ou ICLR).
- **Com ResNet e 3 seeds** batendo o backprop em custo sem perder muita acurácia: um artigo
  principal de conferência.
- **Hardware:** também tem apelo para hardware analógico ou de osciladores, porque o mecanismo não
  precisa de transporte de pesos.

## Resumo

Tem um núcleo que pode virar paper. O que decide é a rede larga atingir acurácia perto da do
backprop sem perder a vantagem de custo, com 3 seeds e bons controles.
