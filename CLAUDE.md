# Metrok

Pesquisa: uma rede profunda aprende sem backprop se cada neurônio for um oscilador
(metrônomo) e o erro voltar como **dissonância de fase**, propagada só entre camadas
vizinhas e corrigida só nos neurônios dissonantes.

Plano completo (fonte da verdade para hipótese, etapas, portões e métricas):
https://claude.ai/artifact/H2KvyJ3tL6ToUccjcZwYw6 — é um Claude Doc; leia com as
ferramentas do conector de Docs, não com read_artifact nem web-fetch.

**Direção atual (2026-12-05): os satélites, não a regra de fase.** O erro desce por um caminho de
volta separado (pesos de escuta B, aprendidos por sincronia), em blocos de 1/8 da camada de cima,
com volta linear (a oscilação não contribuiu na ablação). A regra de fase abaixo fica como histórico:
funciona, mas custa 7–15× o backprop. Detalhes e motivos em `docs/plano.md` ("Direção atual").

## Ambiente

- Pacotes com **uv**, nunca pip. `uv add <pkg>`, `uv add --dev <pkg>`, `uv run <cmd>`.
- Python 3.12 (`.python-version`). PyTorch com CUDA.
- GPU: RTX 2060, **6 GB**. Tudo até a etapa 3 (ResNet-18 no CIFAR-10) precisa caber aí.
- Comandos:
  - `uv run pytest`
  - `uv run ruff check . && uv run ruff format .`
  - `uv run mlflow ui` para ver as rodadas

## A regra (resumo)

Por lote: forward normal → T passos de Kuramoto sem alvo (θ livre) → saída presa no
alvo (classe certa em 0, erradas em π) e mais T passos (θ empurrada) →
dᵢ = 1 − cos(θ_emp − θ_livre) → só neurônios com dᵢ > τ atualizam:

    Δθ_i  = K Σ_{j ∈ N(i)} w_ij sin(θ_j − θ_i)        # só camadas adjacentes
    ΔW_ij = η · 1[d_i > τ] · sin(θ_i^emp − θ_i^livre) · a_j

Variantes: V1 (pesos W na volta), V2 (matriz fixa aleatória B, como DFA), V3 (sem τ),
V4 (ruído σ na fase livre). Hiperparâmetros: K, T, τ, η, σ.

Baselines: **Backprop** e **DFA** (Nøkland 2016), mesma arquitetura, dados e seeds.

Etapas com portão: 0 toy (XOR, espirais) → 1 MLP 784-256-256-10 no MNIST →
2 CNN pequena no CIFAR-10 → 3 ResNet-18 no CIFAR-10. Ablação H1 / H2 / Total nas
etapas 1–3.

## Regras de implementação

- **Interface única**: classe `LearningRule` com `Backprop`, `DFA`, `PhaseDissonance`.
  Arquitetura, dados e loop de treino são compartilhados; só a regra muda.
- `DFA` e `PhaseDissonance` rodam em `torch.no_grad()` com atualização manual dos
  pesos. Se o autograd guardar o grafo, a comparação de memória com o backprop não vale.
- **Mesmo estado inicial**: por seed, gerar os pesos uma vez, salvar o `state_dict` e
  carregar o mesmo arquivo em todas as regras. Matriz B e fases iniciais vêm de
  `torch.Generator` próprios, para não deslocar a sequência aleatória dos pesos.
  Ordem dos dados com gerador próprio no `DataLoader`. `cudnn.deterministic = True`.
- 3 seeds por configuração (torch, numpy, random); reportar média ± desvio.
- Mesmo tamanho de lote para todas as regras dentro de uma etapa.
- fp32 nas etapas 0 e 1; fp16 nas fases só a partir da etapa 2, se precisar.
- Toda rodada registra no MLflow: config, métricas por época e
  `torch.cuda.max_memory_allocated` (zerar com `reset_peak_memory_stats` antes).

## Decisões de implementação (fora do plano)

- **Sinal**: a fase é codificada ao contrário da ativação (0 = ligado, π = desligado), então
  θ_emp − θ_livre na saída vale βπ(p − y). Por isso o passo é ΔW = −η·sin(Δθ)/(βπ)·a_j, que é a
  fórmula do plano com o sinal trocado. Com β → 0, a saída dá o gradiente exato da CE.
- **β (força do empurrão)**: com o alvo preso por inteiro (β = 1), uma saída totalmente errada
  vai a π, e sin(π) = 0 faz a atualização sumir. O padrão é β = 0.1.
- **Codificação inicial das fases**: escondidas θ = π(1 − tanh)/2, saída θ = π(1 − softmax).
  Na fase livre a saída fica presa na própria predição.
- **V2**: B substitui W^{l+1} no acoplamento de volta, ainda só entre vizinhos.
- **span**: fases em [0, span·π]; 1 = plano. Na etapa 1 o padrão é 0.1 (ver Etapa 1).
- **Controle `readout`**: só a saída aprende. Toda regra precisa ficar bem acima dele.
- Todas as regras escrevem `.grad` e usam o mesmo otimizador (Adam por padrão).
- **τ adaptativo** (`--tau-mode percentile --tau-pct P`, o padrão do CLI): atualiza os (100 − P)%
  mais dissonantes de cada camada, por lote. O τ fixo do plano (1e-4) trava a V2: a dissonância
  escondida começa em ~1e-7.
- **Precisão**: d = 2 sin²(Δ/2), nunca 1 − cos(Δ), que vira 0 em fp32 para |Δ| < 3e-4. Δθ
  escondido abaixo de ~1e-6 se perde na própria subtração θ_emp − θ_livre em fp32: não usar K
  ou β muito menores que os padrões sem passar as fases para fp64.
- **Dispositivo**: na etapa 0 CPU e GPU têm a mesma velocidade (o custo é overhead); em redes do
  tamanho da etapa 1 em diante, a GPU é 20–28× mais rápida. A mesma seed dá números um pouco
  diferentes em CPU e em GPU, então só compare rodadas feitas no mesmo dispositivo.

## Etapa 0

`uv run python -m metrok.experiments.stage0 --seeds 0 1 2 --device cpu` (em CPU é mais rápido
nesse tamanho). XOR com **2** escondidos: com 8, o `readout` já resolve. Espirais com 2 voltas,
128 escondidos, 600 épocas, lr 0.03. Padrões da fase: K = 0.05, T = 2, β = 0.1, τ percentil 50.

## Etapa 1

`uv run python -m metrok.experiments.stage1` (GPU, 6 processos, ~5 min para tudo com 3 seeds).
MLP 784-256-256-10 tanh, Adam lr 1e-3, lote 128, 20 épocas. Ablação H1 / Total; com 2
escondidas o H2 coincide com o H1 e não roda à parte. No modo `phase_layers`, o sinal de fase da
camada mais baixa com fase desce por autograd (regra da cadeia) até a entrada.

**Achado principal: `span`.** O acoplamento leva o erro multiplicado por cos(θ_k − θ_i). Com
fases em [0, π] (span = 1, como no plano) e 10 classes, a maioria das saídas fica em θ ≈ π, e o
fator vira ≈ −cos θ_i: o sinal troca conforme a ativação do neurônio. No começo do treino o
alinhamento ainda é bom (cos 0.77), mas cai para ~0 depois de poucas épocas, e todas as
variantes ficaram abaixo do `readout`. Com span = 0.1 a maior diferença de fase é 0.1π e o fator
fica sempre positivo. Padrões da etapa 1: span = 0.1, T = 8, K = 0.2, σ = 0.005, mobility. O fp64 nas fases
dá o mesmo resultado do fp32, então a precisão não é o gargalo.

**Achado 2: `mobility`.** No Total, o cosseno da 1ª camada com o gradiente caía de 0.60 para
0.15 ao longo do treino: o Δθ descia de uma camada para a outra sem o fator f'(z), e a tanh
satura. Com o drive de cada neurônio × f'(zᵢ) (local), o cosseno fica em 0.90–0.97 e o Total
chega a 97.7% em 10 épocas. Desligar o acoplamento de baixo sozinho não ajuda. Padrão da etapa 1:
`mobility=True`, acoplamento de baixo ligado (como no plano). Ressalva: com span pequeno +
mobility, a dinâmica fica no regime linear e calcula quase a regra da cadeia (cos ≈ 1), como o
Equilibrium Propagation. A novidade possível está no mecanismo local, não num sinal diferente.

**Resultado da etapa 1 (3 seeds, 20 épocas, GPU, 8.4 min): portão passa.** Total V1 97.75 ± 0.16,
V3 97.52, V2 97.37, contra DFA 97.25 e backprop 97.63. V4 (ruído) quebra: 89.6%. A regra de
fase é ~7× mais lenta por época (T = 8, duas relaxações) e não economiza memória.

**Achado 3: memória.** Do jeito que está implementada, a regra de fase usa 2.5 a 3.7× mais
memória por passo que o backprop (sonda com MLP 784-2048×k-10, lote 2048): ela guarda todas as
ativações, como o backprop, e ainda θ_livre e θ_emp de todas as camadas. O DFA também usa mais
que o backprop. Para o MLP da etapa 1 a métrica não distingue nada (~9 MB de buffers fixos do
CUDA). `step_mem_mb` = pico − memória já alocada no começo da época, lido antes da avaliação.
Para economizar memória de verdade seria preciso uma versão em streaming (camada por camada,
fases in-place), e mesmo assim o teto provável é empatar com o backprop.

## Etapa 2

`uv run python -m metrok.experiments.stage2 [--rule ...] [--ablation ...]` (aceita várias de cada).
`SmallCNN`: conv 32 (s1) → conv 64 (s2) → conv 128 (s2) → densa 10, tanh, sem pooling (redução
por stride, para toda camada ser linear com transposta simples). CIFAR-10 em uint8 na GPU,
normalizado por lote (`Split.transform`), sem aumento de dados. Avaliação em lotes de 1000.

- `LayerNet` (em `models/mlp.py`) dá às regras operações locais que valem para densa e conv:
  `forward_nobias` (acoplamento de baixo = a própria convolução), `transpose` (acoplamento de
  cima = convolução transposta, ou seja, só o campo receptivo) e `set_param_grads`.
- Padrões: os da etapa 1, com **T = 4**. T = 4 alinha tanto quanto T = 8 (cos 0.98 a 1.00) pela
  metade do custo; T = 2 não alcança a 1ª camada.
- **Custo**: ~57 ms por passo contra ~4 ms do backprop (~15×). O gargalo é a banda de memória
  (θ da 1ª conv = 16 MB por tensor, ~30 passadas elementwise por passo de fase). `torch.compile`
  dá só −8%. A GPU satura com 1 processo, então rodar em paralelo não acelera; padrão `jobs = 1`. Com
  `jobs > 1`, o `epoch_time_s` de cada rodada sai inflado pela disputa pela GPU e não serve para comparar.
- Exploratória (1 seed, 10 épocas): Total V1 59.1% e V3 58.9% contra DFA 50.5% e backprop 55.6%.
- O DFA quebra nas convoluções (1 época: 36.8%, abaixo do `readout`), como o plano previa.

Os CLIs mostram uma barra de progresso (tqdm) em épocas somadas de todas as rodadas, com ETA.

## Métricas por rodada

Acurácia de teste, pico de memória de GPU, tempo por época, dᵢ médio por camada,
fração de neurônios com dᵢ > τ, cosseno entre ΔW da regra e o gradiente do backprop.

## Layout

- `src/metrok/` — `rules/` (backprop, dfa, phase, control), `models/`, `data/`, `train.py`, `metrics.py`, `seeding.py`, `experiments/stageN.py`
- `tests/` — pytest
- `data/`, `mlruns/`, `checkpoints/` — gerados, fora do git

## Estilo

- Código e identificadores em inglês; docs e comentários podem ser em português.
- ruff, linha de 100 colunas.
