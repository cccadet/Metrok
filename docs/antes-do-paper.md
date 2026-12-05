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

## Atualização após a ablação (2026-12-04)

- O ganho **não vem da oscilação** (volta linear dá o mesmo) nem de detalhe de código (nosso código
  com pesos exatos = backprop, 61,8%). Vem da volta **não ser exatamente Wᵀ**: em blocos (67,6%) ou
  aprendida por sincronia (69,3%); juntas, 68,3 ± 0,2% (20 épocas) e 70,7% (50 épocas), contra
  ~61% e 56,9% do backprop.
- A história do paper muda: o achado é "volta imperfeita/estruturada aprende e generaliza melhor que
  o gradiente exato, e é mais barata"; os satélites são um jeito de fazer isso sem copiar pesos. A
  metáfora dos metrônomos foi o caminho, não a causa.
- Teste decisivo antes de escrever: aumento de dados e ResNet-18 (efeitos de regularização costumam
  sumir aí), baselines meProp/ssProp/FA, e uma hipótese testada para o porquê.

## Busca de literatura (2026-12-04): volta esparsa em blocos

A ablação mostrou que o ganho vem da volta esparsa em blocos (cada neurônio recebe o erro só de 1/8
da camada de cima), não da oscilação. A busca não achou nenhum trabalho com volta fixa em blocos
ganhando do backprop exato. Os mais próximos:

- **meProp** (Sun et al., 2017): backprop só nos k maiores componentes do gradiente; relata acurácia
  igual ou um pouco maior. A esparsidade é dinâmica (top-k), não em blocos fixos.
- **ssProp** (2024, arXiv 2408.12561): mantém o gradiente só nos top-K canais de saída na volta e
  argumenta que isso reduz o sobreajuste. É afirmação dos autores, sem controle direto contra o
  gradiente exato. Mais próximo do nosso achado; precisa ser lido com cuidado.
- **Stochastic backprop / gradient dropout** (Fang et al., NeurIPS 2022): máscaras na volta, com
  ganhos pequenos (0,5–1,7 pontos) de uma máscara sobre outra, não sobre o backprop exato.
- **DFA esparso** (Crafton et al., 2019, arXiv 1903.02083): retorno aleatório fixo e esparso; empata
  com o DFA denso, não ganha do backprop.
- **Deep Learning without Weight Symmetry** (2024, arXiv 2405.20594): retorno esparso degrada FA e
  DFA; testado só no MNIST.
- **Dendritos segregados** (Guerguiev et al., 2017, arXiv 1610.00161): retorno com 20% dos pesos
  funciona se reescalado.
- **SAL** (2026, arXiv 2601.21561): sem backprop, com esparsificação; relata ganho sobre o baseline
  em 9 de 10 bases, com explicação cautelosa (a esparsidade ajudaria a generalizar).
- **Espelho de pesos** (Akrout et al., 2019): aprender o retorno por ruído e correlação, o parente
  mais próximo dos satélites.

Leitura: a ideia geral "volta esparsa pode ajudar a generalizar" tem precedentes (meProp, ssProp,
SAL), mas não achei a forma específica (blocos fixos de canais, retorno aprendido sem copiar pesos,
6–7 pontos acima do backprop exato e 30% mais barato). A busca não é exaustiva: antes de escrever,
ler ssProp, meProp e SAL por inteiro e comparar contra eles no mesmo cenário.

## Atualização após o aumento de dados (2026-12-05)

Com recortes e espelhamento, 3 seeds, 50 épocas: controle 74,0 ± 0,2%, satélites 72,9 ± 0,5%,
backprop simples 69,6 ± 0,4%. **A vantagem de acurácia era regularização e some.** O paper "volta
imperfeita generaliza melhor que o gradiente exato" não se sustenta.

O que ainda pode virar texto:

1. **Relatório técnico honesto:** a dissonância de fase reduz à regra da cadeia (span pequeno +
   mobility), a oscilação não contribui (ablação), e o ganho de volta imperfeita some com aumento
   de dados. Vale como alerta sobre comparações sem aumento.
2. **Custo (workshop):** empate de acurácia com ~30% menos tempo por época, sem copiar pesos. Antes,
   rodar a versão C (pesos exatos em blocos) com aumento: se empatar com os satélites, a contribuição
   é só a volta esparsa em blocos, que tem precedentes (ssProp, meProp), e os satélites (quase um
   espelho de pesos, cos 0,98–1,00) não acrescentam.
3. **Voltar à pergunta original:** um mecanismo em que a oscilação faça diferença de verdade.
