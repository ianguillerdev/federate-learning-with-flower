# Federated Learning with Flower

Implementação de aprendizado federado utilizando PyTorch e a Message API do Flower, com foco no estudo de estratégias de seleção de clientes.

## Implementação

- Classificação de imagens do MNIST com uma MLP.
- Particionamento IID dos dados entre 10 clientes.
- Agregação de parâmetros com FedAvg.
- Seleção aleatória de clientes por meio de uma estratégia personalizada.

## Executando o projeto

Requisitos: Python 3.12 e uv.

```bash
uv sync
uv run flwr run . --federation-config="num-supernodes=10" --stream
```

Recomenda-se a execução em Linux devido às limitações do Ray no Windows.

## Resultados

Experimento com 3 rodadas federadas, 3 épocas locais e participação de 50% dos clientes por rodada.

| Rodada | Train loss | Eval loss | Accuracy |
|---|---:|---:|---:|
| 1 | 0.3280 | 0.2756 | 91.78% |
| 2 | 0.2247 | 0.2090 | 93.86% |
| 3 | 0.1610 | 0.1736 | 94.83% |

## Próximos passos

- [ ] Particionamento Non-IID
- [ ] Implementação de outras estratégias personalizadas de seleção (DEEV, POC e etc)
- [ ] Comparação experimental entre estratégias
- [ ] Implementar fine-tuning com LoRA transmitindo apenas as matrizes de menor rank entre servidor e cliente