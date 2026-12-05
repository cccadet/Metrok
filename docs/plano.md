# Plano experimental — Aprendizado por dissonância de fase

2026-12-03 · cópia do Claude Doc original: https://claude.ai/artifact/H2KvyJ3tL6ToUccjcZwYw6

## Direção atual (2026-12-05): satélites, não a regra de fase

A partir daqui o objeto de estudo são os **satélites com escuta em blocos**: o erro desce por um
caminho de volta separado (pesos de escuta B), em que cada neurônio escuta só o seu bloco de 1/8 da
camada de cima, e B é aprendido por sincronia (ruído e correlação), sem copiar W. A regra de
dissonância de fase do plano original fica como histórico: funciona (etapas 0–2), mas calcula quase
a regra da cadeia e custa 7–15× o backprop em tempo e 2,5–3,7× em memória.

Por quê:

- **Custo:** com escuta 1/8, a volta de cada convolução custa 1/8 da do backprop; na rede larga,
  cada época ficou ~30% mais rápida (49 s contra 70 s), com ~10% menos memória.
- **Acurácia:** com aumento de dados, 72,9 ± 0,5%, entre o backprop simples (69,6%) e o backprop com
  ganho e limiar (74,0%). A vantagem de acurácia sem aumento era regularização.
- **A oscilação não contribui:** a volta linear dá o mesmo resultado (ablação). Daqui em diante os
  satélites usam volta linear; a fase sai do caminho crítico.

Perguntas em aberto: a economia se mantém na ResNet-18 (etapa 3)? Os satélites acrescentam algo à
volta em blocos com os pesos exatos (versão C)? Quanto disso é um espelho de pesos (Akrout 2019)?

## Status em 2026-12-04

O texto do plano, a partir de "Hipótese", é o original. Esta seção resume onde estamos. Detalhes
de implementação e números completos estão no `CLAUDE.md` e no MLflow (`uv run mlflow ui`).

### Etapas

| Etapa | Situação | Resultado |
|---|---|---|
| 0 — XOR e espirais | Portão passa (V1, V3) | XOR com 2 escondidos (com 8, o `readout` sozinho já resolve) |
| 1 — MLP no MNIST | Portão passa (3 seeds, 20 épocas) | Total V1 97,75 ± 0,16; V3 97,52; V2 97,37; DFA 97,25; backprop 97,63; V4 quebra (89,6) |
| 2 — CNN no CIFAR-10 | Só exploratória (1 seed, 10 épocas); rodada oficial interrompida | Total V1 59,1; V3 58,9; DFA 50,5; backprop 55,6; DFA abaixo do `readout` na 1ª época |
| 3 — ResNet-18 | Não começou | — |

![Etapa 1](../reports/stage1_e20.png)

![Etapa 2 exploratória](../reports/stage2_e10.png)

### Desvios do plano que a regra precisou para funcionar

- **Sinal invertido:** a fase é codificada ao contrário da ativação (0 = ligado), então ΔW leva o
  sinal trocado em relação à fórmula do plano.
- **β:** a saída é empurrada só uma fração (0,1) do caminho até o alvo. Com o alvo preso por
  inteiro, uma saída totalmente errada vai a π e sin(π) = 0 apaga a atualização.
- **τ adaptativo** (percentil por camada): o τ fixo travava a V2.
- **span = 0,1:** fases em [0; 0,1π] em vez de [0, π]. Com [0, π], o fator cos(θ_k − θ_i) do
  acoplamento troca de sinal e todas as variantes ficaram abaixo do `readout` no MNIST.
- **mobility:** o drive de cada neurônio é multiplicado por f'(z). Sem isso o sinal se perde na
  tanh saturada.
- **T = 4 a 8** passos por relaxação.

### O que aprendemos

- **A regra, do jeito que funciona, é uma regra da cadeia cara.** Com span pequeno e mobility, a
  dinâmica fica no regime linear e o ΔW tem cosseno 0,9 a 1,0 com o gradiente do backprop, como no
  Equilibrium Propagation. Os ajustes que fizeram a regra funcionar foram escolhidos pelo
  alinhamento com o gradiente, o que puxa o desenho para o backprop por construção.
- **Custo:** ~7× o backprop por época no MNIST e ~11× na CNN (23 s contra 2 s). Cada lote faz
  2 relaxações × T passos, com acoplamento de cima e de baixo e seno e cosseno juntos (canais em
  dobro).
- **Memória:** 2,5 a 3,7× a do backprop por passo. A regra guarda as ativações, como o backprop, e
  ainda θ livre e θ empurrada de todas as camadas. Uma versão em streaming (fases no lugar, liberar
  cada camada depois de usada) no máximo empataria com o backprop. Do jeito que está, o portão de
  memória da etapa 3 não passa.

### Exploração nova: ajuste por ruído dirigido (`experiments/noise_probe.py`)

Objetivo: fugir da relaxação e do gradiente. Ajustar uma vez só, com ruído, só nos neurônios que
mais precisam, e manter o ajuste se um forward de teste mostrar que a perda caiu. CIFAR-10, CNN da
etapa 2, 1 seed, 1 neurônio por camada por lote, ruído 0,5 × a escala dos pesos.

| Versão | Teste em 50 épocas (pico) | Tempo × backprop |
|---|---|---|
| Backprop (Adam) | 55,2% (57,6%) | 1,0 |
| Dissonância por projeção fixa, teste no mesmo lote | 22,8% (25,1%) | ~2,1 |
| Acaso, teste no mesmo lote | 18,6% (23,9%) | ~0,8 |
| Caminho de culpa (dissonância só pelo neurônio escolhido), com sinal, teste em outro lote | 17,9% (21,0%) | 1,9 |
| Dissonância por todas as conexões, com sinal, ajuste só no mais dissonante | 21,1% (23,3%) | 2,5 |
| Acaso, teste em outro lote | 18,2% (21,3%) | 1,1 |

- Todas as versões com ruído param em ~20% e depois pioram.
- **O gargalo é a direção nos pesos, não a escolha do neurônio.** Saber qual neurônio mexer e para
  que lado ele deve ir não diz como mexer nos pesos dele (até 1.152 por filtro). Um ruído
  aleatório nesse espaço melhora muito pouco por passo, a limitação conhecida do aprendizado por
  perturbação.
- **O teste quase não filtra.** Com ruído e sinal trocado, um dos dois lados quase sempre melhora
  qualquer lote, então os ajustes são aceitos em ~90% das vezes e o ruído se acumula.
- **O caminho de culpa perde o sinal.** Nas duas primeiras camadas, o sinal que ele dá concorda
  com o gradiente verdadeiro em 40 a 62% das vezes. Com a dissonância descendo por todas as
  conexões, a concordância vai a 91 a 99%.

### Correção única na rede toda, dirigida pela dissonância (`--select spread|source`)

Sem ruído e sem teste. Uma descida de cima para baixo (um passo de Kuramoto por camada, pesos
reais) dá o Δθ de cada neurônio. Cada neurônio muda os pesos de entrada no sentido do seu Δθ ×
a atividade que chega (a fórmula do plano), uma vez por lote. O que muda entre as versões é quanto
cada neurônio recebe:

- **spread p:** peso (d / d_máx)^p. p = 0 dá o mesmo peso a todos; p maior concentra a correção
  nos mais dissonantes.
- **source k:** os k mais dissonantes de cada camada são a origem e recebem peso 1. Os vizinhos
  recebem na proporção da dissonância que a origem causa neles (para cima pelos pesos de saída
  dela, para baixo pelos de entrada).

O passo de cada camada tem norma η·‖W‖ (η = 0,01, SGD, sem Adam), span 0,1. CIFAR-10, CNN da
etapa 2, 1 seed, 50 épocas. A passada de fase usa kernels fundidos (`torch.compile`); sem isso ela
sozinha custava mais que um passo inteiro de backprop.

| Versão | Pico (época) | Final (50) | Tempo × backprop | cos com ∇ na 1ª camada, época 50 |
|---|---|---|---|---|
| Backprop (Adam) | 58,0% (16) | 55,2% | 1,0 (1,78 s) | — |
| spread p = 0 (todos iguais) | 43,2% (4) | 37,4% | 1,6 | 0,99 |
| spread p = 2 | 44,4% (6) | 32,3% | 1,6 | 0,00 |
| spread p = 4 | 42,6% (3) | 10,0% (diverge) | 1,6 | — |
| source k = 1 | 44,1% (8) | 10,0% (diverge) | 1,8 | — |
| source k = 8 | **48,1% (19)** | 36,5% | 1,9 | 0,79 (2ª e 3ª: 0,00) |

- Dar a direção pela dissonância dobra a acurácia das versões com ruído (~20% → 43–48%) e cabe no
  limite de 2× o tempo do backprop.
- Todas sobem rápido nas primeiras épocas, param em 43–48% e depois pioram.
- **O controle p = 0 aponta o culpado.** Ele concorda 0,99 com o gradiente e mesmo assim para em
  43%, enquanto o backprop com Adam chega a 58%. Logo o limite atual é o passo (tamanho fixo,
  sem Adam e sem decaimento), não a escolha dos neurônios. A comparação entre as versões ainda
  não é justa.
- **Concentrar demais desliga as primeiras camadas.** Com p ≥ 2 ou poucas origens, o cosseno das
  camadas de baixo vai a 0: quase só a saída aprende, e com p = 4 e k = 1 a rede diverge.
- A versão source k = 8 (a origem espalhando a correção pelos vizinhos) teve o melhor pico, 48,1%.

### Caminho de culpa largo e esparso (`--select sparse --k K --decay cos`)

Objetivo: um custo que cresça com o número de neurônios corrigidos (k), e não com a largura da
rede, sem perder o sentido do ajuste. Em cada camada, só os k mais dissonantes passam a
dissonância para baixo, e só pelos pesos deles. Só eles recebem o ajuste (Δθ × atividade de
entrada). A transposta e o gradiente dos pesos custam k·C em vez de C·C. Passo η·‖W[escolhidos]‖
com η = 0,01 decaindo em cosseno, span 0,1, CIFAR-10, 1 seed, 50 épocas. Com k = 128 a dissonância
passa por todos os neurônios (referência completa). Com k grande, a conta bate com a versão
completa (diferença ~1e-9).

| Versão | Pico (época) | Final (50) | Tempo × backprop | cos com ∇ nos escolhidos, época 50 (camadas 1–3) |
|---|---|---|---|---|
| Backprop (Adam) | 58,0% (16) | 55,2% | 1,0 (1,78 s) | — |
| k = 8 | 39,0% (2) | 33,3% | 1,4 | −0,24 / −0,10 / 0,00 |
| **k = 16** | **47,1% (47)** | **47,0%** | 1,5 | 0,75 / 0,89 / 0,95 |
| k = 32 | 44,3% (10) | 44,0% | 1,7 | 0,87 / 0,95 / 0,97 |
| k = 128 (todos) | 43,1% (4) | 41,1% | 1,8 | 0,97 / 0,98 / 0,97 |

Custo por passo em redes mais largas (mesma CNN, lote 128, ms por passo):

| Canais | Backprop | k = 8 | k = 32 | k = 128 | todos |
|---|---|---|---|---|---|
| 32-64-128 | 5,1 | 4,8 | 5,1 | 6,8 | 6,8 |
| 128-256-512 | 32,5 | 18,9 | 20,1 | 44,4 | 77,3 |
| 256-512-1024 | 146,2 | 55,9 | 58,5 | 97,9 | 161,7 |

- **O sentido do ajuste volta com k = 16.** Com 1 neurônio por camada o caminho de culpa acertava o
  sentido 40–62% das vezes; com k = 8 ainda se perde (cos ≈ 0). Com k ≥ 16, o ajuste dos escolhidos
  concorda 0,75–0,97 com o gradiente.
- **Corrigir menos neurônios foi melhor que corrigir todos.** k = 16 terminou em 47,0% e ainda
  subia na época 50, sem a queda das outras versões; corrigir todos parou em 41–43%.
- **Em rede larga o custo cai abaixo do backprop.** Na rede 8× mais larga, k = 8 a 32 custa
  ~2,5× menos que um passo de backprop. Na rede pequena, o custo fixo de cada operação domina e
  as versões ficam 1,4–1,8× mais lentas.
- **Ainda falta acurácia.** Mesmo com tudo, a regra fica em ~47% contra 58% do backprop com Adam.
  (A causa do teto foi achada depois, na seção seguinte: faltava f'(z), não era o otimizador.)

### Adam só nos escolhidos e a derivada local (`--opt adam --mobility`)

`RowAdam`: Adam com momentos e contador de passos por neurônio, mexendo só nas linhas escolhidas.
Lr 1e-3, como o backprop.

**Causa do teto de 41–43%.** Mesmo com Adam e concordância de 0,95–1,00 com o gradiente, a regra
completa parava em 41%. Trocando o sinal camada por camada pelo gradiente verdadeiro, o defeito
estava nas duas primeiras convoluções: o Δθ é a mudança desejada na *ativação*, e o ajuste dos
pesos precisa dela na *pré-ativação*, ou seja, × f'(z) do próprio neurônio (a mesma correção
`mobility` da etapa 1, informação local). A concordância do vetor da camada esconde isso, mas o
Adam trabalha peso por peso e amplia o erro. Com f'(z), a 1ª época empata com o backprop (47,4%
contra 47,1%). Os testes anteriores (spread, source, sparse com passo normalizado) não tinham esse
fator.

**Rede pequena (32-64-128), 20 épocas, 1 seed:**

| Versão | Pico (época) | Final (20) | s/época (× backprop) | Tempo até 55% |
|---|---|---|---|---|
| Backprop (Adam) | 58,0% (16) | 57,6% | 1,78 (1,0) | ~9 s |
| k = 8 | 56,5% (20) | 56,5% | 2,74 (1,5) | 45 s |
| **k = 16** | **59,2% (12)** | **59,1%** | 2,93 (1,6) | 17 s |
| k = 32 | 58,2% (19) | 57,4% | 3,41 (1,9) | 21 s |
| k = 128 (todos) | 58,2% (16) | 57,5% | 3,46 (1,9) | 17 s |

**Rede larga (256-512-1024), 20 épocas, 1 seed:**

| Versão | Pico (época) | Final (20) | s/época (× backprop) | Tempo total |
|---|---|---|---|---|
| Backprop (Adam) | 55,8% (20) | 55,8% | 70,4 (1,0) | 1.405 s |
| k = 16 | 41,1% (18) | 39,8% | 24,5 (0,35) | 495 s |
| k = 32 | 44,8% (20) | 44,8% | 25,7 (0,36) | 514 s |

- **Na rede pequena a regra empata ou passa o backprop em acurácia.** Com k = 16 (metade dos
  neurônios da 1ª camada, um oitavo da 3ª), 59,1% no fim contra 57,6%, a 1,6× o tempo por época.
- **Na rede larga cada época custa ~1/3 da do backprop, mas aprende muito mais devagar.** Em 20
  épocas a regra não chega a 45%; o backprop passa de 48% na 1ª época (67 s). No tempo total para
  a mesma acurácia, o backprop ganha.
- **O que importa é a fração de neurônios corrigidos, não o número.** k = 16 é metade da 1ª camada
  na rede pequena e 6% na larga (1,5% na 3ª). Para aprender no mesmo ritmo, k teria que crescer com
  a largura, e aí o custo volta a crescer junto.

### Conjectura 1: afinar o neurônio, não as conexões (`experiments/tuning_probe.py`)

Cada neurônio tem ganho e limiar próprios (Adam lr 1e-2). A cada lote a dissonância desce uma vez
(com f'(z)) e só ganho e limiar mudam; as conexões são consolidadas a cada N lotes (Adam lr 1e-3).
CIFAR-10, rede pequena, 20 épocas, 1 seed.

| Versão | Pico (época) | Final (20) | s/época |
|---|---|---|---|
| Backprop (Adam) | 58,0% (16) | 57,6% | 1,72 |
| **Controle: backprop com ganho e limiar (mesmo esquema)** | **64,0% (16)** | **63,6%** | 1,88 |
| Afinação, conexões fixas | 33,6% (13) | 32,7% | 2,36 |
| Afinação, conexões a cada 100 lotes | 47,6% (18) | 47,0% | 2,46 |
| Afinação, conexões a cada 10 lotes | 44,3% (16) | 21,6% (instável) | 2,54 |
| Afinação, conexões a cada lote | 63,7% (16) | 62,4% | 3,27 |

- Só afinar os neurônios não basta: com as conexões fixas a rede para em 33%.
- Consolidar as conexões raramente não funciona: a cada 100 lotes dá 47%, a cada 10 fica instável.
- A afinação com conexões a cada lote passa o backprop simples (62,4% contra 57,6%), **mas o
  controle mostra que o ganho vem dos parâmetros de ganho e limiar, não da dissonância**: o backprop
  com o mesmo esquema chega a 63,6%, mais rápido (1,88 contra 3,27 s/época).
- Na rede pequena a passada de dissonância custa mais que o ajuste dos neurônios, então afinar só
  os neurônios não economiza tempo.

### Satélites: o caminho de volta separado do de ida (`experiments/satellite_probe.py`)

Ideia do usuário: um neurônio central faz o cálculo; satélites ao lado dele não entram no
cálculo, escutam a oscilação dos neurônios de cima por pesos próprios (B) e empurram o central por
proximidade. Os satélites aprendem de quem escutar por sincronia: a cada 10 lotes o central oscila
(ruído ξ) e o satélite reforça a escuta de quem responde em fase (B ← 0,9·B + 0,1·⟨Δz ⊗ ξ⟩/σ²).
Mais próximo na literatura: neurônios com dendrito separado para o retorno (Guerguiev et al. 2017,
Sacramento et al. 2018) e o espelho de pesos (Akrout et al. 2019). Mesmo esquema da conjectura 1,
conexões a cada lote, 20 épocas.

| Satélites | Escuta (fração dos de cima) | Pico (época) | Final (20) | cos(B, W) por camada, época 20 |
|---|---|---|---|---|
| Aprendem por sincronia | 100% | 60,4% (20) | 60,4% | 1,00 / 0,99 / 0,47 |
| Aprendem por sincronia | 50% | 59,8% (17) | 58,5% | 1,00 / 0,99 / 0,51 |
| Aprendem por sincronia | 25% | 58,6% (20) | 58,6% | 1,00 / 0,99 / 0,57 |
| Fixos, aleatórios (controle) | 100% | 50,8% (6) | 48,1% | 0,02 / 0,04 / 0,15 |

- **Funciona sem o retorno copiar os pesos de ida.** Os satélites aprendem a escuta só pela
  sincronia e chegam a 60,4%, acima do backprop simples (57,6%) e 3 pontos abaixo do controle com o
  mesmo esquema e os pesos exatos (63,6%).
- **Escutar um quarto dos neurônios de cima custa pouco:** 58,6%. A escuta pode ser esparsa.
- Satélites fixos (sem sincronia) param em 48%: a sincronia é o que faz o retorno funcionar.
- Nas convoluções a escuta aprendida bate com os pesos de ida (cos 0,99–1,00); na camada densa da
  saída fica em 0,5 (8.192 entradas por neurônio, aprende mais devagar).
- Tempo: 3,2–3,3 s/época contra 1,7–1,9 do backprop. A escuta esparsa ainda roda como densa com
  máscara; a economia só aparece com operações esparsas de verdade.

**4 satélites por central (`--mix 4sat`):** 1 escuta a camada de cima (como acima), 2 escutam
vizinhos da mesma camada que oscilam em fase com o central (escuta lateral aprendida pela
correlação das atividades) e 1 escuta a dissonância das entradas do central (camada de baixo, pelos
pesos de entrada dele). Cada satélite é levado à amplitude do de cima e o central se move pela
média. Escuta 100%, sincronia, 20 épocas: **58,1%** (pico na época 20), contra 60,4% só com o de
cima, a 4,8 s/época (contra 3,2). Os satélites laterais e o de baixo diluem o sinal de cima em vez
de acrescentar informação: o erro de um neurônio vem de para onde ele manda a saída, não de quem
está ao lado dele nem de quem o alimenta.

**Escuta esparsa de verdade (`--groups G`, `experiments/satellite_bench.py`).** Os canais de cada
camada são divididos em G grupos e cada central escuta só o grupo correspondente de cima (1/G); a
volta vira uma convolução em grupos (1/G das contas). A densa da saída continua escutando todos.

Acurácia, rede pequena, 20 épocas, 1 seed:

| Escuta | Final (pico) |
|---|---|
| Toda (máscara densa, acima) | 60,4% |
| 1/2 | 61,0% |
| 1/4 | 58,0% (58,7%) |
| 1/8 | 58,4% |
| Backprop simples | 57,6% |

Rede larga (256-512-1024), escuta 1/4, 20 épocas: **38,5% (pico 44,8%)** contra 55,8% do backprop. Na
densa da saída (8.192 entradas por neurônio) a escuta aprendida só chega a cos 0,16 com os pesos de
ida, e a rede larga aprende mal.

Tempo e memória por passo (lote 128; × backprop):

| Canais | Escuta | cudnn livre: tempo / memória | cudnn determinístico (o do treino): tempo / memória |
|---|---|---|---|
| 32-64-128 | toda | 1,67 / 3,34 | 1,43 / 3,34 |
| 32-64-128 | 1/8 | 1,37 / 3,34 | 1,95 / 7,07 |
| 128-256-512 | 1/4 | 1,24 / 3,45 | 1,26 / 3,45 |
| 256-512-1024 | toda | 1,61 / 1,97 | 1,67 / 1,97 |
| 256-512-1024 | 1/4 | **0,85 / 0,90** | 1,79 / 1,95 |
| 256-512-1024 | 1/8 | **0,76 / 0,90** | **0,76 / 0,90** |

- **Escutar 1/2 a 1/8 dos neurônios de cima quase não custa acurácia na rede pequena** (58–61%, todos
  acima do backprop simples).
- **Na rede mais larga, com 1/8, os satélites ficam abaixo do backprop em tempo (0,76×) e memória
  (0,90×) por passo.** É a primeira vez que alguma versão fica abaixo do backprop nas duas medidas.
- **Mas o ganho depende do algoritmo que o cudnn escolhe para a convolução em grupos,** que é mal
  otimizada: em modo determinístico a escuta 1/4 na rede larga custou 1,79× e o treino levou 111 s
  por época contra 70 do backprop. Na rede pequena a memória sobe para 3–7× por causa do espaço de
  trabalho dessas convoluções.
- **Na rede larga a acurácia ainda não acompanha** (38–45% contra 56%). O gargalo visível é a escuta
  da camada densa da saída, que a sincronia aprende devagar com 8.192 entradas.

**Escuta em grupos sem a convolução em grupos do cudnn (`--impl split`, o padrão).** A volta vira G
convoluções comuns, uma por grupo, com C/G canais cada: as mesmas contas (diferença ~1e-6), mas
com os algoritmos de convolução comum, que são estáveis. Por passo, × backprop (tempo / memória):

| Canais | Escuta | cudnn livre: split / grouped | cudnn determinístico: split / grouped |
|---|---|---|---|
| 32-64-128 | 1/8 | 1,44 / 1,38 tempo; 3,34 memória | 1,86 / 1,96 tempo; 3,34 / 7,07 memória |
| 128-256-512 | 1/8 | 1,18 / 1,12 tempo; 3,45 memória | 1,41 / 1,45 tempo; 3,45 / 7,54 memória |
| 256-512-1024 | 1/4 | 0,83 / 0,86 tempo; 0,90 memória | **1,00** / 1,76 tempo; **0,95** / 1,95 memória |
| 256-512-1024 | 1/8 | **0,77** / 0,77 tempo; 0,90 memória | **0,74** / 0,76 tempo; **0,90** / 0,90 memória |

Época de treino real na rede larga (determinístico, como no treino): backprop ~70 s; satélites
1/4 = 65 s (0,93×); **1/8 = 49 s (0,70×)**. Acurácia idêntica à da versão em grupos.

- Com o split, o custo fica estável: na rede larga com 1/8, 30% mais rápido e 10% menos memória
  que o backprop, no treino de verdade.
- Na rede pequena e na média os satélites continuam mais caros. O piso é o mesmo do backprop
  (forward + gradiente dos pesos a cada lote); a escuta esparsa só reduz a volta, e a volta leva
  seno e cosseno (lote dobrado). A memória extra nas redes menores vem das fases guardadas.

**Acurácia na rede larga: o gargalo era a escuta da camada densa (`--dense-listen`).** Na rede larga
cada neurônio da saída recebe 65.536 conexões, e a sincronia por ruído (128 amostras por vez) só
levava a escuta a cos 0,15 com os pesos de ida. Teste com a escuta exata (oracle, só diagnóstico):
50,2% na 4ª época, contra 35% antes. Mecanismo **solo**: a cada lote, 2.048 centrais oscilam um de
cada vez (em fila, em ciclo) e os satélites gravam a resposta exata de cima. Em conta, é ler aos
poucos as colunas de W da camada densa (um espelho de pesos com sondas uma a uma). As convoluções
continuam com a sincronia por ruído.

Rede larga, escuta 1/8, densa por solo, 20 épocas, 1 seed: **pico 53,7% (época 17)**, final 46,1%,
49,5 s/época, escuta 0,97–0,99 em todas as camadas. Backprop: 55,8%, ~70 s/época. A acurácia oscila
muito entre épocas (47–54% da 5ª em diante); o passo dos ganhos e limiares (lr 1e-2) provavelmente
está grande demais para a rede larga.

**Estabilizar: passo que decai.** Rede larga, escuta 1/8, densa por solo, 20 épocas, 1 seed. Controle
justo: backprop com o mesmo esquema (ganho e limiar por neurônio, mesmo passo decaindo em cosseno).

| Versão | Pico (época) | Final (20) | s/época |
|---|---|---|---|
| Backprop simples (Adam 1e-3 fixo) | 55,8% (20) | 55,8% | ~70 |
| **Controle: backprop com ganho e limiar, passo decaindo** | 62,6% (13) | **61,5%** | 71,4 |
| Satélites, lr neurônio 1e-2 fixo | 53,7% (17) | 46,1% | 49,5 |
| Satélites, lr neurônio 1e-3 fixo | 57,2% (17) | 49,0% | 49,8 |
| **Satélites, lr neurônio 1e-2 decaindo** | **68,3% (19)** | **68,2%** | **49,8** |

- O passo que decai acaba com a oscilação: a curva sobe sem cair até a época 20.
- **Contra o controle justo, os satélites ganham 6,7 pontos (68,2% contra 61,5%) e são 30% mais
  rápidos por época.** É a primeira vez que a regra passa o backprop com o mesmo esquema.
- Ainda não sei por quê. O controle chega ao pico na época 13 e para, e sem aumento de dados o
  CIFAR-10 sobreajusta muito; a hipótese mais provável é que a volta aproximada (escuta 1/8)
  regularize. Isso precisa ser medido (acurácia de treino) antes de virar afirmação.
- Continua sendo 1 seed.

**3 seeds e acurácia de treino (rede larga, escuta 1/8, densa por solo, passo decaindo, 20 épocas).**
Treino medido em 10 mil imagens do conjunto de treino.

| Versão | Teste (média ± desvio) | Por seed | Treino | s/época |
|---|---|---|---|---|
| **Satélites** | **68,3 ± 0,2%** | 68,2 / 68,1 / 68,5 | 99,1% | ~49 |
| Controle: backprop com ganho e limiar (lr 1e-2), passo decaindo | 61,4 ± 0,8% | 61,5 / 60,6 / 62,1 | 80,7% | ~70 |
| Backprop simples, passo decaindo (seed 0) | 60,8% | — | 88,5% | 70,9 |
| Controle com lr 1e-3 para ganho e limiar (seed 0) | 61,2% | — | 86,8% | 71,3 |

- **A vantagem se repete nas 3 seeds:** 6,9 pontos, bem acima da variação entre seeds.
- **Não é controle mal ajustado:** o backprop fica em ~61% com ou sem ganho e limiar, e com passo
  1e-2 ou 1e-3 para eles.
- **Não é regularização:** os satélites decoram mais o treino (99% contra 81–88%) e mesmo assim
  generalizam melhor. Eles aprendem mais nas mesmas 20 épocas.
- Ainda não se sabe de onde vem o ganho: da volta esparsa em blocos, da oscilação ou dos
  satélites. Ablação necessária: backprop com volta exata mas esparsa em blocos (1/8); satélites com
  volta linear (sem seno e cosseno); escuta toda contra 1/8.

### Ablação: de onde vem o ganho (rede larga, seed 0, passo decaindo)

| Rodada | Volta | Oscilação | Teste (20 ép.) | Treino | s/época |
|---|---|---|---|---|---|
| Backprop com ganho e limiar (controle, 3 seeds) | exata, completa | — | 61,4 ± 0,8% | 81% | 71 |
| **G: nosso código, pesos exatos completos, linear** | exata, completa | não | **61,8%** | 80% | 74 |
| C: pesos exatos em blocos (1/8), linear | exata, em blocos | não | 67,6% | 100% | 42 |
| B: pesos exatos em blocos (1/8), fase | exata, em blocos | sim | 66,4% | 89% | 48 |
| D: escuta toda aprendida (sincronia), fase | aprendida (cos 0,98–1,00) | sim | 69,3% | 100% | 115 |
| A: satélites 1/8, linear | aprendida, em blocos | não | 68,1% | 99% | 43 |
| Satélites 1/8, fase (3 seeds) | aprendida, em blocos | sim | 68,3 ± 0,2% | 99% | 49 |

Treino mais longo (50 épocas, seed 0): backprop com passo decaindo 56,9% no fim (pico 59,2% na
época 30, piora depois); **satélites 70,7%** (pico 70,8%), 49 s/época contra 70.

- **G fecha a dúvida de implementação:** com os pesos exatos completos, o nosso código se comporta
  como o backprop (61,8% contra 61,4%). O ganho não é detalhe de código.
- **O ganho aparece quando a volta não é exatamente a transposta dos pesos**, de dois jeitos que
  funcionam sozinhos: restringir a volta a blocos (C, 67,6%) ou usar a escuta aprendida por
  sincronia, mesmo quase igual aos pesos (D, 69,3%).
- **A oscilação não contribui:** a volta linear dá o mesmo resultado (A 68,1% contra 68,2%) e é mais
  barata. Com os pesos exatos em blocos, a fase atrapalha um pouco (66,4% contra 67,6%).
- **Com mais treino, a vantagem cresce:** o backprop sobreajusta e piora; os satélites seguem
  subindo.
- Com a volta imperfeita, a rede decora o treino mais rápido (99–100% contra ~80–88%) *e* generaliza
  melhor. Ainda sem explicação.

### Aumento de dados: a vantagem some (rede larga, 3 seeds, 50 épocas)

Recortes aleatórios (borda de 4 pixels) e espelhamento horizontal só no treino, na GPU, com gerador
próprio (`--augment`): todas as versões veem os mesmos recortes na mesma seed. Passo decaindo
(cosseno) em todas. Treino medido em 10 mil imagens sem aumento.

| Versão | Teste no fim (média ± desvio) | Por seed | Treino | s/época |
|---|---|---|---|---|
| Controle: backprop com ganho e limiar (lr 1e-2) | **74,0 ± 0,2%** | 73,7 / 74,1 / 74,1 | 77,8% | 72 |
| Satélites 1/8 (densa por solo, `--consolidate 1`) | 72,9 ± 0,5% | 72,3 / 73,1 / 73,2 | 76,8% | 49 |
| Backprop simples | 69,6 ± 0,4% | 70,1 / 69,6 / 69,2 | 73,6% | 70 |

Sem aumento, na seed 0 e com 50 épocas: satélites 70,7%, backprop simples 56,9%.

- **A vantagem dos satélites era regularização.** Com aumento, nenhuma versão decora o treino
  (73–78%, perto do teste) e todas sobem até a última época. Os satélites ficam 1,1 ponto abaixo do
  controle e 3,3 acima do backprop simples: na prática, empatam com o backprop. A diferença de
  7–14 pontos sem aumento não se repete.
- **O que resta é custo:** mesma faixa de acurácia com ~30% menos tempo por época. Mas a economia
  vem da volta em blocos (1/8), que a versão C (pesos exatos em blocos, sem satélites) também tem.
  Falta medir C com aumento para saber se os satélites acrescentam alguma coisa.
- **O controle é instável:** colapsa uma vez em cada seed (época 20, 11 e 14: de ~60% para ~19%) e
  se recupera conforme o passo decai, terminando em primeiro. O ganho e o limiar com passo 1e-2
  ajudam no fim mas desestabilizam no meio; os satélites têm quedas menores (10–20 pontos) e o
  backprop simples nenhuma.
- Na primeira tentativa os satélites rodaram com `--consolidate 10` (o padrão do script), e não 1
  como nas referências: 29% na época 10 contra 42% da referência. Rodada descartada; os logs agora
  gravam o comando completo na 1ª linha.

### Etapa 3: ResNet-18, medida de custo (portão de tempo não passa)

Implementação sem grafo (`models/resnet.py`, `rules/satellites.py`, `experiments/stage3.py`): ida e
volta manuais com os kernels fundidos do PyTorch (BatchNorm, ReLU, convolução); só a volta das
convoluções muda entre as regras. A volta manual com Wᵀ dá os mesmos gradientes do autograd
(teste em fp64). Blocos fixos de 1/8. Lote 128, aumento de dados, `cudnn.deterministic`.

| Regra | ms/passo | Memória do passo (MB) |
|---|---|---|
| Backprop (autograd) | 84,7 | 639 |
| Manual, Wᵀ completo | 85,9 | 659 |
| Blocos de W exatos (C) | 80,6 | 607 |
| Satélites (com a sincronia a cada 10 passos) | 86,5 | 777 |

Por convolução (ms, lote 128): a volta para baixo completa custa ~0,6–1,3 ms; em 8 blocos ela
**não** fica 8× mais barata. Separada em 8 convoluções (split), fica mais lenta em todos os
estágios; com a convolução em grupos do cudnn, cai à metade só nos estágios de 256 e 512 canais
(0,36 contra 0,64; 0,35 contra 0,79) e piora no de 64. Com lote 512 o quadro é o mesmo.

- Na ResNet-18 de CIFAR as convoluções são pequenas (64–512 canais, mapas de 32 a 4 pixels): o
  passo é dominado por custo fixo de kernel e por banda de memória, não por conta. A volta em
  blocos tira conta, e conta não é o gargalo aqui. Na rede larga (256-512-1024, mapas grandes)
  era.
- Teto da economia escolhendo o melhor kernel por camada: ~4% do passo.
- A memória da sincronia (ruído do tamanho da entrada de cada camada) sobe o pico; dá para
  baixar usando parte do lote.

### Etapa 3: ResNet-18 larga, medida de custo (a economia volta com a largura)

`--width k` multiplica os canais por k. Kernel em grupos do cudnn (`--impl grouped`) e sincronia com
32 imagens de ruído (`--sync-batch 32`; o ruído não depende da atividade, só da forma).
ms por passo (memória do passo em MB):

| Largura | Lote | Backprop | Blocos de W (C) | Satélites | Satélites × backprop |
|---|---|---|---|---|---|
| ×1 | 128 | 84,9 (639) | 74,8 (604) | 76,3 (607) | **−10%** |
| ×2 | 128 | 223,1 (1241) | 182,2 (1249) | 185,7 (1250) | **−17%** |
| ×3 | 128 | 451,3 (1922) | 358,9 (1931) | 381,5 (1931) | **−15%** |
| ×4 | 64 | 416,3 (1738) | 298,3 (1492) | 311,0 (1488) | **−25%** |

- Com `--impl split` (8 convoluções separadas) a economia é menor em toda largura (×1: −2%; ×2: −11%).
- ×4 com lote 128 não cabe com folga nos 6 GB: o cudnn fica sem área de trabalho e tudo empata
  (~1080 ms); com split, falta memória. Com lote 64 a economia aparece.
- Como na rede larga, a economia cresce quando a conta passa a dominar o passo. A memória fica
  igual à do backprop (a volta manual guarda o mesmo que o autograd), exceto na ×4.

### GPT pequeno no TinyShakespeare: os satélites ficam bem atrás (seed 0)

`experiments/gpt.py`, receita do nanoGPT (`shakespeare_char`: 6 camadas, 6 cabeças, d = 384,
contexto 256, lote 64, dropout 0,2, AdamW, 5000 iterações), em fp32. Volta manual sem grafo
(confere com o autograd em fp64, com e sem dropout). Blocos fixos, um por cabeça (G = 6), nas 4
camadas densas de cada bloco; atenção, LayerNorm, embeddings e saída com volta exata.
Referência publicada do nanoGPT: melhor validação 1,4697.

| Regra | Melhor validação | Validação final | Treino final | ms/iter | Memória do passo |
|---|---|---|---|---|---|
| Backprop (autograd) | **1,4767** (iter. 1750) | 1,7266 | 0,59 | 365 | 3819 MB |
| Blocos de W exatos (C) | 1,6286 (iter. 5000) | 1,6286 | 1,37 | 325 | 3306 MB |
| Satélites | 1,6839 (iter. 5000) | 1,6839 | 1,45 | 328 | 3306 MB |

- **O backprop reproduz o benchmark** (1,4767 contra 1,4697).
- **Os blocos perdem 0,15 (C) e 0,21 (satélites) de validação** em relação ao melhor do backprop.
  É muito nessa escala. Os satélites aprendem os blocos (cos 0,97–1,00 a partir da iter. 1000)
  e ficam ~0,06 atrás de C, pelo atraso e ruído da cópia.
- Os blocos não sobreajustam (treino 1,37–1,45, perto da validação) e ainda melhoravam na
  iteração 5000, mas o passo já tinha decaído ao mínimo; o backprop chega a 1,48 já na iteração
  1750.
- **Custo:** ~10% mais rápido por iteração (com avaliações; 7% no passo puro) e 13% menos memória,
  mas a memória menor vem do motor manual (a versão manual com Wᵀ completo também fica em ~3,2 GB),
  não dos blocos.
- Provável causa da perda: com blocos fixos, o erro de cada cabeça fica no seu grupo do fluxo
  residual em todas as camadas. A atenção mistura tokens, mas nenhuma camada densa mistura grupos
  na volta (só o LayerNorm, pouco).

### GPT: blocos embaralhados quase não ajudam (seed 0)

`--shuffle`: blocos fixos, mas cada camada sorteia uma vez quais neurônios formam cada grupo, para o
erro se misturar entre grupos ao subir pela rede.

| Versão | Blocos fixos | Blocos embaralhados |
|---|---|---|
| C (blocos de W exatos), melhor validação | 1,6286 | 1,6099 |
| Satélites, validação na iteração 3000 | 1,7510 | 1,7471 (rodada interrompida aqui) |
| (backprop, melhor validação) | 1,4767 | — |

- Misturar os grupos melhora só ~0,02 na versão C e ~0,004 nos satélites. **A partição não é a
  causa principal da perda**; o mais provável é cada neurônio receber só 1/6 do erro.
- O embaralhamento custa duas cópias com índice por camada e apaga a vantagem de tempo (satélites
  320,8 ms/iter contra 315,6 do backprop).
- Teste que separaria "quanto se escuta" de "estrutura" (não rodado): C com G = 2 (escuta 1/2)
  contra escuta em faixa (o grupo, o anterior e o posterior) com G = 6 (também 1/2). Com escuta de
  1/2, a volta custa quase o mesmo que a do backprop e o ganho de tempo no GPT some.

### Próximo passo em discussão

Os satélites são a parte mais nova até aqui: retorno separado, aprendido por sincronia, que pode
ser esparso. Na rede larga, com escuta 1/8, densa por solo e passo decaindo, chega a 68,2% contra
61,4 ± 0,8% do backprop com o mesmo esquema (3 seeds: 68,3 ± 0,2%), 30% mais rápido e com 10% menos
memória. A ablação mostrou que o ganho vem da volta não ser exatamente a transposta dos pesos (em
blocos ou aprendida), e não da oscilação. Falta: aumento de dados, ResNet-18, baselines (meProp,
ssProp, feedback alignment) e uma explicação do efeito.

## Hipótese

Uma rede profunda pode aprender sem backprop se cada neurônio for tratado como um metrônomo e o
erro for transmitido como dissonância de fase, propagada só entre vizinhos e corrigida só nos
neurônios dissonantes.

**Pergunta de pesquisa:** uma regra local de dissonância de fase chega perto da acurácia do
backprop, usando menos memória que ele e treinando melhor que o Direct Feedback Alignment (DFA)?

O que seria novo: o DFA já manda o erro direto para cada camada, e o predictive coding já usa
erros locais. A combinação de erro como fase, propagação apenas entre vizinhos e atualização
seletiva dos dissonantes não apareceu nas buscas feitas até agora. Uma revisão de literatura mais
funda deve acontecer antes da etapa 3.

## Regra de dissonância

Cada neurônio i ganha uma fase θᵢ além da ativação aᵢ. O forward é o normal; as fases só existem
para levar o erro de volta.

1. **Forward:** calcula as ativações aᵢ da rede como sempre e guarda só as da camada atual e da
   vizinha.
2. **Fase livre:** roda T passos de Kuramoto sem alvo e registra θᵢ(livre).
3. **Fase empurrada:** prende a fase da saída no alvo (classe certa em 0, as erradas em π) e roda
   mais T passos, registrando θᵢ(empurrada).
4. **Dissonância:** dᵢ = 1 − cos(θᵢ(empurrada) − θᵢ(livre)).
5. **Atualização seletiva:** só os neurônios com dᵢ > τ mudam seus pesos de entrada.

Acoplamento entre vizinhos (só camadas adjacentes) e atualização local:

```latex
\Delta\theta_i = K \sum_{j \in \mathcal{N}(i)} w_{ij} \sin(\theta_j - \theta_i)
```

```latex
\Delta W_{ij} = \eta \, \mathbb{1}[d_i > \tau] \, \sin\big(\theta_i^{\text{emp}} - \theta_i^{\text{livre}}\big) \, a_j
```

Comparar a fase livre com a empurrada resolve o problema de "o que é dissonante numa camada
escondida": é o quanto aquele neurônio teve que se mexer quando o alvo apareceu. A ideia vem do
Equilibrium Propagation, aplicada a fases.

Variantes a testar:

| Variante | Acoplamento usado na volta | Pergunta que responde |
|---|---|---|
| V1 | Os mesmos pesos W do forward | A regra funciona no caso mais simples? |
| V2 | Matriz fixa aleatória B (como no DFA) | Precisa de simetria entre ida e volta? |
| V3 | V1 sem o limiar τ (todos atualizam) | A seletividade ajuda ou só atrasa? |
| V4 | V1 com ruído na fase livre | O ruído ajuda a sair de sincronias erradas? |

Hiperparâmetros: K (força de acoplamento), T (passos), τ (limiar), η (taxa de aprendizado) e, na
V4, σ (nível de ruído).

## Baselines

Toda variante roda contra duas referências, com a mesma arquitetura, os mesmos dados e as mesmas
seeds.

| Baseline | O que é | Por que entra |
|---|---|---|
| Backprop | Gradiente exato pela regra da cadeia | Teto de acurácia e referência de memória |
| DFA | Erro da saída projetado direto em cada camada por matriz fixa aleatória | O concorrente mais próximo: também dispensa a regra da cadeia |

A ideia só vale a pena se ficar entre os dois em acurácia e abaixo do backprop em memória. Se
empatar com o DFA, a fase não está acrescentando nada.

## Etapas experimentais

Quatro etapas em escala crescente, cada uma com um portão: só se avança quando a anterior passa no
critério. Dentro de cada etapa, a regra entra aos poucos: primeiro em uma camada, depois em mais,
depois na rede inteira.

**Ablação camada a camada (vale para as etapas 1 a 3):**

1. **H1:** regra de dissonância só na última camada escondida; o resto treina com backprop.
2. **H2:** regra na metade final da rede; a metade inicial com backprop.
3. **Total:** regra em todas as camadas, sem backprop nenhum.

Se H1 funciona e o Total não, o problema está em levar a dissonância longe, não na regra em si.

**As etapas:**

0. **Sanidade (toy).** Rede de 2 camadas em XOR e em espirais 2D. Objetivo: confirmar que as
   fases sincronizam, que livre e empurrada diferem e que a rede aprende alguma coisa.
   - Portão: resolver XOR e superar 90% nas espirais.
1. **MLP no MNIST.** Arquitetura 784-256-256-10. Rodar V1 a V4, mais as ablações H1, H2 e Total.
   - Portão: Total acima de 95% de acurácia de teste, e acima do DFA ou empatado com ele usando
     menos iterações.
2. **CNN pequena no CIFAR-10.** Três camadas convolucionais e uma densa. É aqui que o DFA costuma
   quebrar.
   - Portão: Total supera o DFA com folga clara (ex.: 5 pontos ou mais).
3. **ResNet-18 no CIFAR-10.** Testa o efeito das conexões residuais na propagação da dissonância.
   - Portão: acurácia dentro de 10 pontos do backprop, com menos memória de GPU.

A ResNet-50 só entra se a etapa 3 passar, e provavelmente em outra máquina.

## Métricas e critérios de parada

Cada rodada registra as mesmas métricas, para que backprop, DFA e as variantes sejam comparáveis
linha a linha.

| Métrica | Como medir | Por que importa |
|---|---|---|
| Acurácia de teste (%) | Média e desvio de 3 seeds | Resultado principal |
| Pico de memória de GPU (MB) | `torch.cuda.max_memory_allocated` | É a promessa da ideia |
| Tempo por época (s) | Relógio de parede | Os T passos de fase custam caro |
| Alcance da dissonância | Média de dᵢ por camada ao longo do treino | Mostra se o erro chega nas primeiras camadas |
| Fração de neurônios atualizados (%) | Neurônios com dᵢ > τ por passo | Mede a seletividade |
| Alinhamento com o gradiente | Cosseno entre ΔW da regra e o gradiente do backprop | Diz se a regra aponta na direção certa |

**Critérios de parada:**

- Etapa 1 sem nenhuma variante acima do DFA depois de uma busca razoável de K, T, τ e η: parar e
  revisar a regra antes de subir de escala.
- Dissonância média das primeiras camadas perto de zero durante todo o treino: o erro não está
  chegando lá. Aumentar T ou K antes de continuar.
- Cosseno com o gradiente perto de zero ou negativo: a regra está aprendendo outra coisa.
  Investigar antes de otimizar hiperparâmetros.

## Riscos

O maior risco é a dissonância não chegar às primeiras camadas: se ela só anda entre vizinhos, cada
camada a mais custa mais passos de fase.

| Risco | Sinal de que está acontecendo | Mitigação |
|---|---|---|
| Dissonância some com a profundidade | Média de dᵢ cai a quase zero nas primeiras camadas | Aumentar T ou K; testar a V2 com atalhos diretos como no DFA |
| Fases não convergem (oscilam sem parar) | θ livre muda muito entre os passos finais | Reduzir K ou o passo; adicionar amortecimento |
| Convoluções quebram a regra, como quebram o DFA | Etapa 2 bem abaixo da etapa 1 em ganho sobre o baseline | Acoplamento só dentro do campo receptivo; fase compartilhada por canal |
| Limiar τ trava o aprendizado | Fração de neurônios atualizados perto de 0% | τ adaptativo (ex.: percentil de dᵢ por camada) |
| Custo de tempo inviável | Época mais de 10x mais lenta que o backprop | T pequeno (4 a 8) e fases em meia precisão |
| Ideia já publicada | Aparece em revisão de literatura | Revisão antes da etapa 3; reposicionar como comparação ou extensão |

## Infraestrutura e reprodutibilidade

Tudo até a etapa 3 cabe numa RTX 2060 (6 GB na versão padrão), desde que a regra rode fora do
autograd.

- **Framework:** PyTorch. A regra de dissonância roda dentro de `torch.no_grad()`, com atualização
  manual dos pesos. Sem isso o autograd guarda o grafo e a comparação de memória com o backprop
  perde o sentido.
- **Mesmo estado inicial:** para cada seed, gerar os pesos iniciais uma vez, salvar o `state_dict`
  em disco e carregar esse mesmo arquivo em backprop, DFA e em todas as variantes. A ordem dos
  dados também é a mesma (gerador do `DataLoader` com seed própria). A matriz B do DFA e as fases
  iniciais vêm de geradores separados (`torch.Generator`), para não mexer na sequência do resto.
  Ativar `torch.backends.cudnn.deterministic = True` e conferir que duas rodadas idênticas de
  backprop dão a mesma curva antes de comparar qualquer regra.
- **Interface única:** uma classe `LearningRule` com três implementações (`Backprop`, `DFA`,
  `PhaseDissonance`). Arquitetura, dados e loop de treino são compartilhados; só a regra muda.
- **Seeds:** 3 por configuração, fixadas em `torch`, `numpy` e `random`; reportar média e desvio.
  Fixar a seed não basta para garantir o mesmo ponto de partida: o DFA sorteia a matriz B e a
  regra de fase sorteia as fases iniciais, o que desloca a sequência aleatória e muda os pesos
  iniciais entre as regras.
- **Registro:** cada rodada salva configuração, métricas por época e pico de memória num
  rastreador de experimentos (MLflow, por exemplo).
- **Precisão:** fp32 nas etapas 0 e 1; testar fp16 nas fases a partir da etapa 2, se o tempo
  apertar.
- **Tamanho de lote:** o mesmo para todas as regras dentro de cada etapa, para a memória ser
  comparável.

## Referências

- [Direct Feedback Alignment Provides Learning in Deep Neural Networks](https://arxiv.org/abs/1609.01596)
  — Nøkland, 2016. Baseline DFA.
- [Equilibrium Propagation](https://arxiv.org/abs/1602.05179) — Scellier e Bengio, 2016. Origem da
  comparação entre fase livre e empurrada.
- [Artificial Kuramoto Oscillatory Neurons](https://arxiv.org/abs/2410.13821) — Miyato, Löwe,
  Geiger e Welling, ICLR 2025.
- [Kuramoto Orientation Diffusion Models](https://arxiv.org/abs/2509.15328) — Song et al.,
  NeurIPS 2025. Kuramoto com ruído.
- [Oscillatory State-Space Models (LinOSS)](https://arxiv.org/abs/2410.03943) — Rusch e Rus,
  ICLR 2025.
- [Harnessing omnipresent oscillator networks as computational resource](https://arxiv.org/abs/2502.04818)
  — reservoir computing com Kuramoto.
