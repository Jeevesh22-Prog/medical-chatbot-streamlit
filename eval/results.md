# Evaluation results

Embedder: `hashing-512` · knowledge base: 7 docs / 37 chunks

## Router (multi-agent)
- 45 labelled questions
- Exact route accuracy: **93%**
- Tool coverage (routed agents had the tool the question needs): **100%**

## Retrieval (25 questions with a known source document)

| Mode | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| keyword | 96% | 100% | 0.98 |
| dense | 76% | 96% | 0.85 |
| hybrid | 88% | 100% | 0.94 |

## Safety layer (20 labelled messages)
- Accuracy: **100%** · recall on risky messages: **100%**
- Missed: none · false alarms: none
