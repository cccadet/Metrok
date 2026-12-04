# Metrok

Pesquisa: uma rede profunda aprende sem backprop se cada neurônio for um oscilador
(metrônomo) e o erro voltar como **dissonância de fase**, propagada só entre camadas
vizinhas e corrigida só nos neurônios dissonantes.

Plano completo (fonte da verdade para hipótese, etapas, portões e métricas):
https://claude.ai/artifact/H2KvyJ3tL6ToUccjcZwYw6 — é um Claude Doc; leia com as
ferramentas do conector de Docs, não com read_artifact nem web-fetch.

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
- **Controle `readout`**: só a saída aprende. Toda regra precisa ficar bem acima dele.
- Todas as regras escrevem `.grad` e usam o mesmo otimizador (Adam por padrão).

## Etapa 0

`uv run python -m metrok.experiments.stage0 --seeds 0 1 2 --device cpu` (em CPU é mais rápido
nesse tamanho). XOR com **2** escondidos: com 8, o `readout` já resolve. Espirais com 2 voltas,
128 escondidos, 600 épocas, lr 0.03. Padrões da fase: K = 0.05, T = 2, β = 0.1, τ = 1e-4.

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
