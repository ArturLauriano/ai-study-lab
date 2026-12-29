# AI Study Lab

Laboratório pessoal de estudos de inteligência artificial de Artur Lauriano. O objetivo é compreender os fundamentos dos LLMs, relacionar a matemática às arquiteturas modernas e experimentar os trade-offs de implementação com exemplos reproduzíveis.

## Conteúdo

- [Apostila: Transformer e Llama](material/Apostila_Transformer_e_Llama.pdf) — 33 páginas com teoria, diagramas, derivações e exercícios.
- [Quantização em Python](examples/README.md) — explicações, código e testes.
- [Lousa original editável (.excalidraw)](material/Lousa_Transformer_e_Quantizacao.excalidraw) — 412 elementos da sessão de estudos, incluindo os diagramas e cálculos passo a passo. Baixe o arquivo e abra pelo menu **Open** do [Excalidraw](https://excalidraw.com/).
- [Mapa da lousa de estudos](material/mapa-estudos.md) — índice temático.

## Executar exemplos

Python 3.10 ou superior, sem dependências externas.

```bash
python examples/quantization.py
python examples/advanced_quantization.py
python -m unittest discover -s examples -p 'test_*.py' -v
```

Os exemplos comparam quantização uniforme assimétrica UINT4, simétrica INT4 e não uniforme de 3 bits no mesmo vetor; um segundo exercício abre todas as distâncias de um codebook. Há demonstrações de compensação de erro (GPTQ), reescalonamento sensível às ativações (AWQ) e treinamento com quantização simulada (QAT). São implementações didáticas de princípios, não versões completas dos algoritmos nem benchmarks de hardware ou LLMs.

## Trilha de estudos

1. Fundamentos de LLMs — tokenização, embeddings, attention, MLP e treinamento.
2. Transformer original e Llama — projeções, posição, RoPE, normalização e GQA.
3. Infraestrutura — quantização, memória, KV cache e modelos locais/híbridos.
4. Implementação organizacional — arquitetura, dados, governança, avaliação e agentes (em estudo).

## Referências principais

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864).
- Frantar et al., [GPTQ](https://arxiv.org/abs/2210.17323).
- Lin et al., [AWQ](https://arxiv.org/abs/2306.00978).
- Jacob et al., [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877).

Os exemplos são sintéticos e não contêm dados de clientes ou modelos proprietários.
