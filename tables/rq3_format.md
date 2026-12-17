| Model | Passages | Method | 2WQA W | 2WQA M | HQA W | HQA M | PopQA W |
|---|---|---|---|---|---|---|---|
| llama3.2-1b-instruct |  | Vanilla | 74.2 | 95 | 76.8 | 81 | 8.6 |
|  | Original | RAG | 68.3 | 90 | 60.2 | 61 | 7.8 |
|  |  | PRAG | 47.6 | 100 | 60.4 | 98 | 4.8 |
|  |  | PRAG shuffled | 47.4 | 99 | 59.9 | 99 | 2.4 |
|  | Gold | RAG | 68.3 | 92 | 60.9 | 71 | 7.8 |
|  |  | PRAG 1 ep. | 50.2 | 100 | 60.0 | 99 | 4.9 |
|  |  | PRAG shuffled 1 ep. | 49.1 | 100 | 59.7 | 99 | 4.7 |
|  |  | PRAG 8 ep. | 39.9 | 99 | 51.4 | 98 | 9.9 |
|  |  | PRAG shuffled 8 ep. | 40.5 | 99 | 48.5 | 98 | 5.6 |
| qwen2.5-1.5b-instruct |  | Vanilla | 28.2 | 76 | 32.8 | 54 | 12.2 |
|  | Original | RAG | 31.9 | 35 | 37.3 | 24 | 10.0 |
|  |  | PRAG | 27.6 | 79 | 35.9 | 83 | 3.8 |
|  |  | PRAG shuffled | 29.4 | 78 | 35.7 | 86 | 3.3 |
|  | Gold | RAG | 29.8 | 32 | 31.1 | 17 | 10.0 |
|  |  | PRAG 1 ep. | 32.5 | 78 | 43.8 | 76 | 5.7 |
|  |  | PRAG shuffled 1 ep. | 31.1 | 79 | 44.0 | 76 | 5.1 |
|  |  | PRAG 8 ep. | 27.2 | 82 | 33.0 | 90 | 6.5 |
|  |  | PRAG shuffled 8 ep. | 28.7 | 79 | 34.0 | 90 | 4.4 |
| llama3-8b-instruct |  | Vanilla | 29.3 | 91 | 27.7 | 44 | 4.7 |
|  | Original | RAG | 36.0 | 68 | 34.6 | 43 | 7.9 |
|  |  | PRAG | 32.6 | 99 | 38.0 | 96 | 11.3 |
|  |  | PRAG shuffled | 32.0 | 100 | 36.5 | 98 | 6.8 |
|  | Gold | RAG | 33.4 | 74 | 35.0 | 54 | 7.9 |
|  |  | PRAG 1 ep. | 31.6 | 100 | 36.1 | 99 | 8.6 |
|  |  | PRAG shuffled 1 ep. | 31.7 | 100 | 36.2 | 99 | 5.0 |
|  |  | PRAG 8 ep. | 32.2 | 100 | 37.2 | 99 | 11.3 |
|  |  | PRAG shuffled 8 ep. | 32.1 | 98 | 38.2 | 99 | 9.1 |
