# Quantização: exemplos reproduzíveis

Execute a partir da raiz do repositório com Python 3.10 ou superior, sem dependências:

```sh
python examples/quantization.py
python -m unittest discover -s examples -p 'test_*.py' -v
```

## 1. Uniforme assimétrica UINT4

Cada peso recebe um código de 0 a 15. No exemplo da lousa, X = [-2, -0.75, 0.375, 1.25, 4, 0.5, -0.875, 2]. A faixa inclui zero; a escala s é (4 - (-2))/(15 - 0) = 0,4, e o zero point z é clip(round(0 - (-2)/0,4), 0, 15) = 5.

Por exemplo, x = -0,75: x/s = -1,875; round = -2; q = clip(-2+5,0,15) = 3. A reconstrução é x̂ = 0,4(3-5) = -0,8. Erro assinado = -0,8 - (-0,75) = -0,05. O código imprime todos os oito pesos. Python usa arredondamento de empates para o inteiro par; outras implementações podem usar convenções diferentes. A faixa inclui zero mesmo quando todos os pesos são positivos/negativos.

## 2. Uniforme simétrica INT4

Usamos a convenção -7 a 7, com z=0 (o código -8 é reservado/não utilizado). A escala é max(abs(X))/7 = 4/7. Para x=-0,75: q=round(-0,75/(4/7))=-1; x̂=-4/7≈-0,571429. Com distribuição assimétrica, a quantização afim pode ter erro menor por aproveitar a faixa; não é uma regra universal.

## 3. Não uniforme, 3 bits

X = [-2,-0.75,0.68,4], A = 4. O codebook tem 2³=8 níveis **didáticos** (não é NF4): [-1,-0.5,-0.2,-0.05,0,0.15,0.4,1]. Normalize u=x/A. Para cada peso calcule as oito distâncias absolutas; q é o índice da menor distância. O programa imprime a matriz 4×8. Para x=-0,75, u=-0,1875; o código 2 escolhe -0,2 porque a distância 0,0125 é a menor. Reconstrução = A×(-0,2)=-0,8. O índice q não é a Query do Transformer, nem é o próprio peso.

## Comparação no mesmo vetor

A função `compare_same_vector()` calcula código, reconstrução e erro absoluto médio dos três métodos sempre sobre X4, com oito pesos. O codebook usa 3 bits, enquanto os dois uniformes usam 4: não confunda a comparação didática com um benchmark controlado. O caso menor da seção anterior é preservado como demonstração extra da matriz 4×8.

## 4. Memória e efeito na saída

Para WQ 512×64 são 32.768 pesos: FP16 puro = 64 KiB; UINT4 empacotado = 16 KiB. Se cada grupo tem uma escala FP16 (2 bytes) e zero point uint8 (1 byte), com grupos de 8 o total estimado sobe a 28 KiB; grupos de 64, 17,5 KiB. Não conta alinhamento, codebook ou overhead de tensores. A lista Python de inteiros não possui armazenamento real de 4 bits; a conta assume empacotamento. Grupos menores podem preservar melhor distribuições heterogêneas, mas ocupam mais metadados.

O final mostra uma projeção linear 2×4 sintética aplicada a uma entrada de dimensão 4. Compare a saída original e a reconstruída: um erro pequeno por peso pode se acumular em uma multiplicação. Não é um LLM real, não implementa GPTQ, AWQ ou QAT, não demonstra desempenho de kernel ou ganho de velocidade, nem mede perplexidade.


## 5. Intuições de GPTQ, AWQ e QAT

Execute `python examples/advanced_quantization.py`. GPTQ e AWQ usam a mesma linha de pesos [0,15; 1,4], mas entradas sintéticas diferentes para ilustrar as respectivas ideias; QAT usa um único peso treinável para deixar explícito o gradiente.

- **GPTQ:** em uma camada, quantizar um peso muda a saída. Em um problema quadrático de duas coordenadas, fixa-se a primeira coordenada quantizada e corrige-se a segunda pelo erro vezes H12/H22, com H calculado a partir de entradas de calibração. O exemplo demonstra compensação de saída, não o algoritmo GPTQ completo, que usa informações de segunda ordem e procedimentos de quantização em blocos. A compensação antes do arredondamento não garante menor erro após quantizar todos os pesos.
- **AWQ:** uma transformação de escala por coluna, multiplicando pesos e dividindo ativações pela mesma escala, preserva a saída em precisão real. Em seguida quantizamos pesos e comparamos os erros. O exemplo testa escalas candidatas em uma entrada sintética; AWQ real utiliza estatísticas de ativações de calibração e otimizações específicas, não pesquisa uma escala por token em inferência.
- **QAT:** aplica quantização simulada durante treinamento. O peso mestre permanece contínuo; a passagem direta usa peso quantizado e na derivada o STE aproxima a função de arredondamento por uma identidade dentro da faixa. O script faz uma atualização escalar de gradiente e compara a perda antes/depois. Não implementa treinamento de rede real nem as variantes práticas de STE/learned scales.

