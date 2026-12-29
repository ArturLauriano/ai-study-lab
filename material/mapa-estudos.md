# Mapa dos estudos da lousa

Índice dos assuntos estudados; a [lousa original editável](Lousa_Transformer_e_Quantizacao.excalidraw) acompanha o repositório.

| Seção | Conteúdo |
| --- | --- |
| Transformer original | IDs, embeddings, posição senoidal, Q/K/V, atenção, concatenação de cabeças, W^O, residual, normalização, MLP, logits |
| Llama | RMSNorm, SwiGLU, RoPE, GQA, arquitetura decoder-only |
| Perplexidade | Entropia cruzada, probabilidade dos tokens e interpretação da métrica |
| Quantização afim | Escala S, zero point Z, arredondamento e clipping; reconstrução e erro |
| Quantização por grupo | Matrizes WQ, blocos, metadados, pesos FP16 e códigos UINT4 |
| Quantização simétrica | Maior módulo, escala, faixa INT4 simétrica e comparação de erro |
| Não uniforme | Normalização, codebook, matriz de distâncias e argmin |
| GPTQ, AWQ, QAT | Conceitos de calibração, compensação, reescalonamento e treinamento consciente da quantização |

A apostila e os scripts complementam este mapa. Para explorar a cena integral, baixe o arquivo `.excalidraw` e abra-o no Excalidraw; a cópia não depende da sala colaborativa original.
