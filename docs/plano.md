# Plano experimental — Aprendizado por dissonância de fase

2026-12-03 · cópia do Claude Doc original: https://claude.ai/artifact/H2KvyJ3tL6ToUccjcZwYw6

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
