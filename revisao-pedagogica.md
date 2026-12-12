# Como se aprende TDA com este livro?

**Parecer de leitura de *Topological Data Analysis with Julia* · 12 de dezembro de 2026**

> Este parecer é um registro histórico da revisão de `4d8317d`. Os números de linha e os problemas abaixo descrevem a edição anterior. Consulte [o novo fechamento de dígitos](digits.qmd#sec-six-nine), [as atividades](reader-labs.qmd) e [o ambiente atualizado](environment/README.md) para ver as mudanças.

Versão examinada em `4d8317d`. Segui a ordem do [sumário do Quarto](_quarto.yml) e adotei a perspectiva de um estudante que conhece vetores, médias, matrizes e um pouco de Julia, mas nunca estudou topologia. Considerei também onde alguém com menos prática de programação perderia o fio.

[Prioridades](#prioridades) · [Leitura por capítulo](#onde-a-leitura-ganha-e-perde-ritmo) · [Reproduções](#as-nove-reproduções-e-o-encerramento) · [Prosa e precisão](#prosa-e-precisão) · [Teste com alunos](#como-saber-se-a-próxima-versão-funcionou) · [Verificações](#alcance-da-revisão)

## Veredito

**Eu adotaria o livro como texto de um primeiro curso de TDA para esse público, depois de corrigir a experiência de execução.** Para estudo independente, faria mais uma rodada de edição com um objetivo bem específico. Ao terminar cada parte, o leitor deveria conseguir tomar pelo menos uma decisão de análise sem que o texto já tenha decidido por ele.

O melhor momento do livro ocorre quando o quadrado continua desenhado e o seu buraco já morreu. Consigo apontar para as quatro arestas, somar dois triângulos, ver a diagonal cancelar e explicar a um colega por que a classe virou zero. Mais tarde, consigo prever a barra que o computador vai devolver. É uma experiência rara de entender a fórmula, o código e o desenho ao mesmo tempo. Eu usaria essa sequência como referência para o restante do livro.

| Pergunta | Minha avaliação |
|---|---|
| Dá para começar sem topologia? | Sim. A entrada pela topologia geral demora a mostrar sua utilidade. A partir do quadrado, o percurso ganha muita clareza. |
| Há exemplos suficientes? | Sim, inclusive contraexemplos e resultados decepcionantes. Há 50 perguntas com resposta recolhível nos capítulos 1–17 e mais nove nas reproduções. A lacuna está no tipo de trabalho que o aluno faz. |
| Ensina análise de dados? | Ensina muito bem a avaliar limites de uma conclusão. Dá menos prática em inspecionar uma tabela, justificar uma transformação, escolher entre alternativas e escrever o resultado. |
| Ensina Julia suficiente para acompanhar? | Quem já usa matrizes e funções consegue acompanhar boa parte. Compreensões de listas aninhadas, funções anônimas, `dims`, `zip`, `reduce(hcat, …)` e a organização dos pacotes aparecem com pouca orientação. |
| Como está o inglês? | Claro e memorável quando o autor conversa com o leitor sobre um objeto concreto. O ritmo perde força nas aberturas genéricas, nas ressalvas repetidas e em alguns trechos que soam como registro de execução. |

A maior oportunidade editorial está nos dados que já fazem parte do livro. Preparei [quatro atividades em inglês, com Julia e respostas comentadas](reader-labs.qmd). Este parecer registra a leitura anterior às alterações. A edição de dezembro incorpora as atividades e as correções no livro.

## Prioridades

1. **Antes de entregar o livro a uma turma**, liberar os imports do capítulo 9, limpar a saída publicada, documentar a configuração de Julia e testar o primeiro exemplo a partir das instruções do site.
2. **Na edição didática**, antecipar a pergunta do quadrado, mostrar duas filtrações com o mesmo valor de $\beta_1$ e mapas diferentes e retomar o 6 e o 9 na conclusão de dígitos.
3. **Na revisão dos exercícios**, usar o Iris para trabalhar a tabela original, Target para testar reprodutibilidade e as formas para medir o efeito da censura. Abriria espaço para essas atividades reduzindo a repetição de instruções de plotagem e detalhes de execução.

### 1. Tornar a primeira sessão confiável

Segui a instrução do prefácio de abrir uma sessão nova por capítulo. Encontrei três problemas diferentes.

| Onde | O que o estudante encontra | Correção que eu faria |
|---|---|---|
| [Introdução](docs/intro.html), [Mapper](docs/mapper.html) e [dígitos](docs/digits.html) | O HTML contém, respectivamente, 2, 6 e 57 ocorrências de `SYSTEM: caught exception of type :MethodError`. Em dígitos, o primeiro bloco de mensagens mede cerca de 5.957 px de altura numa janela de 1.366 × 850. | Pré-compilar as dependências antes de gerar o livro, renovar as saídas em cache e verificar o HTML resultante. Guardar diagnósticos de compilação no log. Um teste antes de publicar pode sinalizar o reaparecimento de `SYSTEM: caught exception`. |
| [Incerteza](uncertainty.qmd), linhas 51–58 | `#\| include: false` oculta os dois `using`. Copiar o primeiro bloco visível em uma sessão limpa resulta em `UndefVarError: MersenneTwister`. | Remover a linha 53 e deixar os imports visíveis. Testei os dois `using` antes do primeiro bloco. Obtive escore 0,606, valor-p 0,01 e raio exploratório 0,278. |
| [Nuvens](pointclouds.qmd), [incerteza](uncertainty.qmd), [ToMATo](tomato.qmd) e [aplicação](clustering_tomato.qmd) | Com duas threads de trabalho, `pairwise_distance` ou `kde` chamam `tforeach`, indefinido na cópia congelada de `MetricSpaces`. Reproduzi a falha nos quatro capítulos, incluindo os imports no de incerteza. | Documentar `julia --project=. --threads=1` como configuração testada desta edição. Corrigir o caminho paralelo no pacote de origem, gerar outro snapshot e testar com uma e duas threads antes de remover a ressalva. |

Também contei **64 avisos do Makie** sobre `resolution` no tema. Eles aparecem inclusive quando o exemplo já usa `Figure(size = ...)`. Investigaria o tema da sessão de renderização e verificaria a saída depois da correção. Ocultar todos os avisos indiscriminadamente privaria o aluno de diagnósticos úteis.

Esses sintomas exigem respostas diferentes. A introdução e dígitos chegaram ao resultado nas minhas execuções. Em incerteza, a pessoa que copia o HTML de fato fica parada. O problema de paralelismo aparece ao mudar a configuração de execução. Os trechos relevantes na cópia congelada são `MetricSpaces.jl/src/base/distances.jl`, linha 89, e `src/extra/filters.jl`, linha 296.

### 2. Mostrar como sair do site e chegar ao primeiro resultado

Na [introdução](intro.qmd), linha 79, o leitor já deveria estar no diretório do livro. Quem chegou pelo site pode nunca ter clonado um projeto. Acrescentaria um link para baixar o repositório, diria que a pasta correta contém `Project.toml` e `scripts/setup.jl` e separaria “executar os exemplos” de “reconstruir o site”. O próprio [script](scripts/setup.jl) aceita `--no-kernel`. Uma caixa curta resolveria a maior parte da dúvida.

> **Your first Julia session**
>
> Download the [book repository](https://github.com/vituri/TDA_with_julia) and open a terminal in the folder containing `Project.toml`. If you only want to run the examples in Julia, enter the two commands below. The first prepares this edition's packages. The second opens Julia. Paste the chapter's Julia code at the `julia>` prompt.
>
> ```sh
> julia scripts/setup.jl --no-kernel
> julia --project=. --threads=1
> ```
>
> For the first circle, check that `size(M)` is `(2, 40)`. You should find one finite loop with a lifetime of about 1.625. If the matrix has 40 rows, check which direction represents an observation.

Deixaria as instruções para Quarto, Python, Jupyter e o kernel na subseção de reconstrução. A frase da linha 94 sobre uma discussão separada de tempos de execução em dígitos promete mais do que encontrei no capítulo. Removeria a promessa ou incluiria uma medição com compilação, preparação dos dados e ajuste separados.

### 3. Dar ao leitor uma razão para aprender cada definição

O capítulo de topologia tem personalidade. A frase sobre a imaginação que forneceu o material faltante no quadrado é especialmente boa. Hoje ela chega na [linha 121](topology.qmd), depois de abertos, continuidade, homeomorfismos, homotopia e métricas. Como iniciante, minha pergunta durante boa parte desse caminho foi “quando isso vai me ajudar a entender os pontos?”.

Eu abriria o capítulo com um desenho de quatro pontos em linha ao lado dos quatro cantos. Só depois apresentaria abertos e continuidade. Uma abertura possível é a seguinte.

> Here are four dots in a row. Here are four more at the corners of a square. Which set has a hole?
>
> If you picked the square, try tracing the loop with your finger. The moment you leave the first dot, you are already travelling through a place where we made no measurement. Where did the edge come from?
>
> Keep both pictures nearby. By the end of this chapter we will see why a topologist can pair the dots in any order. In the next chapter we will give our ruler a vote.

Isso dá finalidade aos abertos e prepara a distinção entre homeomorfismo e isometria. Manteria a prova sobre bolas pequenas em seu lugar. Moveria a construção da topologia gerada por uma família para uma caixa de aprofundamento. A primeira leitura precisa sobretudo entender a topologia discreta da amostra e por que se constrói outro espaço.

## Onde a leitura ganha e perde ritmo

### Prefácio e introdução

- A epígrafe de Sterne, a capa e o humor já dão voz ao livro. A frase **“we will not teach you Julia”** recebe mais ênfase visual que o convite ao aluno. Eu trocaria as linhas 10–22 do [prefácio](index.qmd) por uma promessa concreta, mantendo os links de apoio e a nota pessoal.
- Em [“A first computation”](intro.qmd), o leitor vê `diagrams[2]` antes de entender que o índice do vetor em Julia começa em 1 e a dimensão de homologia começa em 0. A explicação explícita vem no capítulo 8. Levaria essa frase, a convenção de colunas e a explicação de `cos.(theta)` para antes do primeiro bloco. Também explicaria por que se pedem 41 ângulos para construir 40 pontos. Os dois extremos representam a mesma posição no círculo.
- A tabela de rotas e o guia de notação são bons materiais de consulta. Na leitura linear, colocaria o resultado visual do círculo logo após “Why Topological Data Analysis?”, com um convite para prever o número de pontos no diagrama. Só então ofereceria as rotas, a instalação e o código completo. O bloco de 16 linhas que desenha o gráfico pode ser recolhível.

Uma alternativa de prefácio, preservando a primeira pessoa do autor, seria esta.

> A paper tells you what a method can do. A textbook explains the mathematics. Then the software asks you to choose a radius. How big should it be?
>
> I wrote this book to bring those three conversations together. We will start with four points, predict exactly when a loop should appear, and ask Julia to check our answer. Later we will meet a clustering that earns an excellent score while losing four entire groups.
>
> You can start without a course in topology. A little Julia will help. If you can write a function and select a column of a matrix, you have enough to try the first example.

### Capítulos 2–4 · Do desenho à álgebra

**[Topologia](topology.qmd).** O exemplo de imagem inversa de `(2,6)` e a pergunta sobre `[0,1)` em dois ambientes funcionam bem. Em “homotopy equivalent”, daria a fórmula $H(x,t)=(1-t)x$ para um disco centrado na origem. Pediria ao aluno que acompanhasse um único ponto até $t=1/2$ e tentasse a mesma conta no círculo. Ele vê imediatamente onde a trajetória sai do espaço.

**[Complexos](simplicial.qmd).** As duas coberturas com o mesmo grafo e nervos diferentes são excelentes. Guardaria a figura para um segundo encontro no Mapper, como já acontece. Encurtaria a passagem sobre indução e dominós. As pontes de Königsberg já oferecem a ideia de ignorar detalhes geométricos e conservar relações. O próximo desenho que faz falta é o triângulo equilátero com três discos de raio $1/2$ e depois $1/\sqrt3$. Uma boa pergunta seria “onde está o primeiro ponto que pertence aos três discos?”.

**[Homologia](homology.qmd).** “Two cycles, one class” e a figura 4.3 são dos melhores trechos. O salto ocorre em “When the diagonals enter”, quando o posto de $D_2$ vira 3 sem cálculo. Eu inseriria as duas frases abaixo logo depois da matriz.

> Add the first three columns modulo two. You get the fourth. To see why the first three are independent, look at rows $bc$, $cd$ and $bd$ in those three columns. Each row picks out a different column, giving the $3\times3$ identity matrix.

Antes de dar a fórmula geral para $\beta_k$, explicitaria o desconto em duas etapas. Das seis direções de arestas, três independentes têm de ser descontadas para obter os ciclos. As três direções de ciclos restantes vêm de bordos. A primeira subtração corresponde ao núcleo, a segunda ao quociente. Esse raciocínio é mais útil na primeira passagem do que memorizar a fórmula.

### Capítulos 5–6 · Aprender a olhar a tabela

**[Nuvens de pontos](pointclouds.qmd).** A matriz $2\times3$, o contraexemplo do cosseno e o cálculo da densidade em $0,0,2$ funcionam. O livro diz para procurar valores ausentes, não finitos e repetições, mas os exemplos de CSV logo convertem os campos para `Float64`. Eu pararia antes dessa conversão e mostraria cabeçalho, uma linha, a coluna de rótulos e a unidade observacional. Uma versão propositalmente incompleta de uma linha, construída em memória, bastaria para o aluno localizar o problema e justificar sua decisão.

Há um caso real esperando no próprio repositório. No [Iris](datasets/README.md) há 150 linhas e 147 vetores distintos de medidas. Os registros 10, 35 e 38 coincidem nas quatro medidas, e as notas documentam discrepâncias históricas justamente em 35 e 38. É uma ocasião natural para perguntar que evidência autorizaria excluir uma linha. Na atividade 2, o aluno reencontra essas observações em Mapper.

**[Agrupamento](clustering.qmd).** O passo de k-means em quatro números e a vizinhança DBSCAN em uma reta são bons modelos de explicação. A seção de agrupamento hierárquico anuncia um dendrograma, mas mostra duas nuvens coloridas. Eu desenharia uma árvore para $0,1,4,5$ e poria ao lado as três barras finitas de $H_0$ que terminam em $1,1,3$. O aluno pode prever os pares de observações que a árvore revela e o código de barras omite. Isso prepara a volta ao assunto no capítulo 7.

Uniformizaria também o desvio padrão. Em [nuvens, linha 184](pointclouds.qmd), `corrected = false` usa divisor $n$. Em [agrupamento, linha 89](clustering.qmd), e [Iris, linha 149](mapper.qmd), `std` usa o padrão com $n-1$. As duas convenções são defensáveis. Uma frase evita que o aluno procure um erro ao obter raios ligeiramente diferentes. Preservaria a convenção de cada cálculo já publicado até recalcular suas saídas.

### Capítulos 7–9 · O que exatamente persiste?

**[Persistência](persistence.qmd).** A distinção entre quem sobrevive e quantos sobrevivem merece um exemplo em que olhar apenas os números de Betti dê a resposta errada. O quadrado atual não força essa distinção. Eu colocaria este pequeno desafio logo depois de `Following a class through the maps`.

> At noon we see one unfilled triangle. At one o'clock we still count exactly one loop. Did the original loop survive?
>
> In one experiment we leave the first triangle alone. In another we fill it and, at the same instant, add the three edges of a second triangle on new vertices. The second triangle has no face. Both experiments have $\beta_1=1$ at each observation time. In the first, the old class survives. In the second, it maps to zero and a new class takes its place. The two maps have ranks 1 and 0. Which barcode would you draw for each experiment?

A resposta tem uma barra que cruza as 13h no primeiro experimento. No segundo, uma barra termina às 13h e outra começa nesse instante. São duas filtrações de complexos abstratos. Vale avisar que aqui permitimos um triângulo sem face, como já ocorreu no capítulo 3. Esse contraste dá uma razão para aprender o mapa $\phi_{s,t}$ antes da decomposição em intervalos. Em seguida, a atividade 1 permite experimentar o retângulo e o efeito de parar cedo.

**[Computação](computing_ph.qmd).** O exemplo cubical de $3\times3$ e a figura 8.7, com os mesmos dois intervalos em seis representações, são material de primeira linha. Reordenaria a seção de vetorização. Primeiro, daria as barras e pediria os valores em $t=3$. Depois, mostraria a figura e o código de `PersistenceImage`. Hoje o leitor encontra o objeto ajustado pelo pacote antes de ter um exemplo pequeno de como passou das barras às coordenadas da imagem. Colocaria o toro como desafio opcional, retomado no capítulo 16.

**[Incerteza](uncertainty.qmd).** A tabela das três perguntas é o melhor guia de interpretação do livro. Colocaria essa tabela antes do vocabulário e apresentaria cada termo na hora de usá-lo. Faria três pequenos ajustes.

1. Explicar `sqrt.(rand(rng, n))`. Metade do raio abrange um quarto da área do disco. Se o raio fosse uniforme, metade dos pontos cairia nessa região. A raiz quadrada faz a probabilidade ser $1/4$. Uma linha de Julia passa a ensinar como se escolhe um modelo nulo.
2. Depois da saída 0,606 e 0,01, interpretar primeiro o caso observado, em que nenhum dos 99 escores alcançou o do círculo. O exemplo hipotético com três excedências e 0,04 pode vir depois. Hoje os dois resultados aparecem bem próximos e exigem uma troca de contexto.
3. Na legenda da figura 9.2, escrever *longest finite H₁ lifetime divided by cloud diameter*. O histograma da esquerda usa o escore normalizado. À direita, 0,278 é uma distância de bottleneck. As duas linhas vermelhas respondem a perguntas diferentes e têm unidades diferentes.

### Capítulos 10–14 · Entender de onde vieram os grupos

**[ToMATo](tomato.qmd).** Traria o caminho `10, 6, 4, 5, 8` da linha 140 para logo depois da abertura. O estudante entenderia o objetivo do algoritmo antes de lidar com o limite de candidatos, a busca de vizinhos e o código de desenho. Preservaria o exemplo do platô. Poucos tutoriais mostram com tanta clareza em que ponto a implementação diverge da definição.

O texto antecipa que o grupo pequeno se funde, depois eleva dois limiares ao mesmo tempo. Fiz o controle que o próprio capítulo sugere. Com a mistura, o grafo e a semente do capítulo, obtive a tabela abaixo.

| Limiar de persistência | Altura mínima 0,01 | Altura mínima 0,04 |
|---:|---:|---:|
| 0,01 | 3 grupos positivos | 3 grupos positivos |
| 0,04 | 2 grupos positivos | 2 grupos positivos |

Nenhum dos quatro ajustes gerou rótulo zero. Mantendo a altura mínima em 0,01, os tamanhos 775 e 124 se tornam 899, e o grupo de 801 permanece. Esse pequeno controle ensina o leitor a distinguir uma fusão de uma exclusão por altura.

**[Mapper](mapper.qmd).** As quatro observações à mão, o controle de sobreposição e o Iris formam uma sequência excelente. O exemplo de recolorir antes de trocar o filtro merece ficar. Eu pediria que o aluno provasse a existência de uma aresta usando os índices em `C`. No Iris, 150 observações geram 220 participações. Os dois nós que contêm o registro 10 compartilham 29 registros no ajuste inicial. É um resultado que o aluno consegue verificar mesmo se o desenho mudar por completo.

**[Ball Mapper](ballmapper.qmd).** O contraste entre um anel que parece simples e 977 ciclos no grafo é memorável. Porém, a comparação seguinte muda simultaneamente de 100 para 8 marcos e de raio 0,35 para 0,45. Inseriria uma previsão com os oito marcos fixos. O raio de cobertura já calculado é de aproximadamente 0,390. Logo, 0,35 deixa observações de fora e 0,45 cobre todas. O aluno aprende a escolher um parâmetro usando um diagnóstico.

**[Mapper geral](mapper-general.qmd).** A distinção entre cobertura, refinamento e nervo dá unidade aos três capítulos. O exemplo em forma de oito repete a lição dos muitos ciclos do Ball Mapper. Daria mais espaço à comparação entre `MinCountNerve` e `JaccardNerve` com os mesmos conjuntos. Na linha 218, trocaria *“if cover elements barely overlap, the graph becomes disconnected”* por *“With less overlap, check whether any edge loses its last shared observation. A single shared observation can still keep two groups connected.”* Sobreposições pequenas podem bastar para ligar uma cadeia inteira.

**[Aplicação de ToMATo](clustering_tomato.qmd).** Eu usaria o ARI de 0,970 e a perda dos quatro pequenos grupos de Target para apresentar o livro a um professor de análise de dados. A tabela de contingência ensina por que uma métrica agregada pode recompensar uma solução inadequada para a pergunta. Antes de divulgar os rótulos de referência, pediria duas recomendações diferentes, uma para separar anel e centro e outra para encontrar grupos raros.

A observação da linha 258 sobre permutar os dados merece virar uma experiência. Mantive os 770 pontos, suas densidades e os limiares fixos, permutei os IDs e desfiz a permutação antes de comparar as partições. Com `max_k_ball = 12`, **três das dez permutações** com sementes de 1 a 10 mudaram a partição. Na semente 2, o número de grupos positivos passou de 3 a 18 e o ARI com os rótulos de referência caiu de 0,7893 para 0,5425. Com o limite elevado para 770, as dez permutações concordaram com sua referência, e o grafo original passou de 7.295 a 29.341 arestas. A atividade 3 ensina a investigar o custo dessa escolha. O resultado vale para esses dados e esta implementação.

### Capítulos 15–17 · Fechar a pergunta da aplicação

**[Dígitos](digits.qmd).** A pergunta “Can topology help tell a 6 from a 9?” me fez querer ler. A conclusão traz a acurácia geral e a matriz de confusão de apenas um modelo. Faltou voltar à pergunta que me trouxe até ali. Reexecutei os modelos como definidos e contei as trocas na amostra de teste, sem reajustá-los.

| Modelo | 6 previsto como 9, entre 32 | 9 previsto como 6, entre 38 | Acertos nos 70 exemplos de 6 ou 9 | Acertos em 300 |
|---|---:|---:|---:|---:|
| Excentricidade com ReLU | 8 | 6 | 39 | 201 |
| Cinco filtrações com ReLU | 0 | 0 | 63 | 275 |
| Pixels com classificador linear | 0 | 0 | 63 | 270 |

Uma conclusão em inglês que eu incluiria depois da matriz é a seguinte.

> What happened to the 6 and the 9? Of the 32 handwritten 6s, the eccentricity model read eight as a 9. It also read six of the 38 handwritten 9s as a 6. Adding the directional sweeps eliminated all 14 direct swaps in this test. The model still misread seven of these 70 digits as other numbers. The linear pixel model also got 63 of the 70 right, with no direct swaps. Orientation was useful here. Ordinary pixels preserved it too.

O trecho pode ser auditado no fim do capítulo com o código abaixo. Os rótulos permanecem no intervalo de 0 a 9.

```julia
for (name, model, X) in [("Eccentricity", model_eccentricity, T_eccentricity),
                         ("Five", model_all, T_all), ("Pixels", model_pixels, T_pixels)]
    pred = predict_labels(model, X)
    six_or_nine = (y_test .== 6) .| (y_test .== 9)
    println((model = name,
             six_to_nine = count((y_test .== 6) .& (pred .== 9)),
             nine_to_six = count((y_test .== 9) .& (pred .== 6)),
             correct = count(six_or_nine .& (y_test .== pred))))
end
```

Para estudar o efeito da representação em separado, acrescentaria um comparador linear sobre as cinco filtrações, com o mesmo protocolo de validação. A comparação atual de pixels com topologia muda também a arquitetura. Trataria a decomposição dos erros acima como leitura descritiva do teste já realizado. Novas decisões sobre o modelo devem voltar ao conjunto de validação.

O capítulo contém o maior salto de Julia. Dividiria o bloco das linhas 171–229 em três trechos. Primeiro, uma imagem e seus dois diagramas. Depois, um vetor e seu comprimento. Só então a coleção e o ajuste para os demais conjuntos. Uma conta que torna o código legível é $8\times8+8\times8+2=130$ por filtração neste ajuste. As duas contagens finais se repetem nas cinco varreduras, então entram uma única vez. A matriz final tem $5\times128+2=642$ linhas e 1.000 colunas. Conferi `size(X_all) == (642, 1000)`. Essa é a mesma convenção de colunas da introdução, agora com uma imagem inteira por observação.

**[Séries temporais](timeseries.qmd).** Os seis valores que viram duas janelas e a senoide que vira círculo são ótimos. Eu colocaria a senoide antes do enunciado de Takens. Para explicar a matriz de coeficientes da linha 189, desenvolveria uma única linha usando $\sin(t+\ell)=\sin(t)\cos\ell+\cos(t)\sin\ell$. Depois mostraria por que a segunda frequência acrescenta duas colunas. A seção promete comparação com um espectro, mas a comparação é verbal. Eu incluiria os espectros dos sinais comparados ou daria à seção um título como *“What a spectrum could tell us”*.

**[Formas](shapes.qmd).** Esta aplicação é a continuação mais direta do capítulo 8. Para quem quer praticar homologia persistente, eu sugeriria a ordem 8 → 9 → 17 → 16 → 15, com os pré-requisitos dos capítulos iniciais. O texto explica bem a censura, mas com $T=3$ a lista de contagens contém quinze zeros. Há uma verificação com um intervalo artificial para o caso censurado. Falta ver uma consequência nos dados. Mantendo as mesmas nuvens e reduzindo $T$ para 1,2, encontrei **15 barras sem morte observada em nove nuvens**. A distância entre os dois primeiros toros passou de 1,2995 para 1,0912. A atividade 4 permite ao leitor investigar por que a escolha importa.

Na figura 17.1, cada nome aparece três vezes e a diagonal de zeros sobe da esquerda para a direita. Numeraria as amostras por tipo e guiaria o leitor por duas células com valores explícitos. Também distinguiria a nuvem gaussiana produzida por `:blob` da bola sólida usada como analogia na tabela. A gaussiana tem suporte em todo o espaço tridimensional.

## As nove reproduções e o encerramento

A parte de reproduções é um diferencial do livro. Ela ensina o estudante a examinar a distância entre um artigo, os dados disponíveis e o que o programa de fato calculou. Hoje há uma troca de gênero. Saí de uma aula em que podia acompanhar cada passo e entrei em relatórios de pesquisa com comandos, hashes, variantes e tabelas grandes. A [abertura da parte](reproducing-papers.qmd) já sugere dois modos de leitura. Eu os tornaria visíveis dentro de cada capítulo.

Na primeira tela, colocaria **a pergunta, a figura ou tabela decisiva, a divergência e uma pergunta para responder**. Manteria os detalhes de aquisição e auditoria mais abaixo, com uma âncora para quem vai reproduzir. Ofereceria como primeiras escolhas o capítulo 18 para quem gostou de Mapper e o 22 para quem gostou de persistência. Os demais podem ser lidos por interesse.

| Capítulo | O que merece ficar na primeira leitura | Uma intervenção editorial |
|---|---|---|
| [18 · Reaven–Miller](reproduction-mapper2007.qmd) | A cadeia obtida com a largura automática e a árvore que aparece com uma largura maior | Antecipar a comparação dos seis grafos da linha 235. Pedir que o leitor escolha dois com o mesmo número de intervalos antes de conhecer a grade de 480 configurações. |
| [19 · Lum](reproductions/lum2013.qmd) | A ordem das amostras diverge entre tabelas. Usar o desfecho como filtro já separa os grupos. | Mover os quatro pacientes fictícios da seção sobre o desfecho para antes da primeira rede. Perguntar se permutar os rótulos destruirá a pureza dos nós. |
| [20 · Chazal](reproductions/chazal2013.qmd) | Dois grupos podem concordar visualmente e ainda divergir em oito atribuições. | Mostrar o exemplo de sete vértices mencionado na auditoria. Levar o detalhe sobre falta de espaço no disco do autor para o README. |
| [21 · Perea–Harer](reproductions/perea-harer2015.qmd) | A relação entre borda e centro da faixa de Möbius explica por que o corpo de coeficientes muda a resposta. | Apresentar a relação $2z$ antes da tabela e pedir uma previsão para cada corpo. A definição de matriz de Gram se repete nas linhas 201 e 210. |
| [22 · Estabilidade](reproductions/stability2007.qmd) | Somar 0,1 a todos os vértices dá um caso em que o limite é atingido em $H_0$. | Começar por essa translação e pedir a previsão. Em seguida, passar às 80 comparações com perturbações diferentes. |
| [23 · Fasy](reproductions/fasy2014.qmd) | A mesma barra muda de decisão quando muda o tamanho da subamostra. | Começar pela tabela com $b=100$ e $b=144$. Distinguir o raio de bola, o raio de confiança $c$ e a vida mínima $2c$. Fundir as explicações repetidas de $o(n/\log n)$ nas linhas 74 e 76. |
| [24 · Nicolau](reproductions/nicolau2011.qmd) | Projetar $(3,4)$ em um eixo dá significado ao resíduo antes dos milhares de coordenadas. | Mostrar o exemplo bidimensional mais cedo. Transformar a coincidência entre 22 nós e 22 tumores em uma pergunta de leitura da tabela. |
| [25 · Coordenadas circulares](reproductions/circular-coordinates2011.qmd) | Distribuir $(1,0,0)$ em três terços conserva o período e retoma o triângulo do capítulo 4. | Preservar esse exemplo completo. Na tabela dos raios, trocar `1/3` por *inner radius 1, outer radius 3*. A primeira leitura sugere a fração um terço. |
| [26 · Reininghaus](reproductions/reininghaus2015.qmd) | A conta de uma barra e a diferença entre escolher uma escala com e sem os rótulos de avaliação | Mostrar uma divisão de 300 formas em 210 e 90, seguida das dobras internas, antes do código que carrega os resultados de validação cruzada. |

**Condição para repetir os experimentos.** A indicação de que basta o repositório do livro vale para o núcleo. O [setup do capítulo 18](reproductions/experiments/mapper2007/scripts/setup.jl) também procura os pacotes congelados. Nos outros oito, os scripts ou manifestos apontam para repositórios irmãos. Por exemplo, [estabilidade](reproductions/experiments/stability2007/setup.jl) procura dois pacotes na pasta superior e [Fasy](reproductions/experiments/fasy2014/setup.jl) inclui `PersistenceInference.jl`, ausente dos seis snapshots principais. Colocaria essas condições na tabela de abertura, junto ao diretório inicial e ao primeiro comando aplicável. Quem deseja apenas ler os resultados pode usar as figuras e tabelas salvas.

**[Resumo](summary.qmd), [índice de termos](glossary.qmd) e [referências](references.qmd).** Manteria as cinco perguntas finais e a distinção entre os três sentidos de *kernel*. Acrescentaria ao índice entradas diretas para *barcode*, *persistence diagram*, *lifetime*, `threshold`, `cutoff`, *Mapper* e *ToMATo*. São termos que alguém tentará localizar literalmente. Aproximaria a bibliografia do trabalho do estudante indicando um primeiro destino por rota, como a figura de Reaven–Miller ou o exemplo da estabilidade com translação.

## Prosa e precisão

A voz do livro vale ser preservada. *“The phrase ‘something that is not there’ is good intuition and a terrible algorithm”* introduz um problema computacional em uma linha. *“If you already see a loop, your imagination has kindly supplied the missing material”* ensina enquanto faz graça. Já a nota sobre matemáticos enlouquecendo e a expressão *“the terrifying single line”* em [continuidade](topology.qmd) antecipam medo justamente quando o leitor está tentando entender quantificadores. Eu substituiria a segunda por *“Read the formula as a challenge. You choose the allowed error in the output. I must find a small enough change in the input to meet it.”*

| Local | O que me fez parar | Edição sugerida em inglês |
|---|---|---|
| [Introdução](intro.qmd), linha 13 | “an exotic animal” tem voz, mas passa rápido para a definição de discreto. | *“A topologist looks at forty dots arranged in a circle and sees forty separate pieces. How do we get the circle back?”* |
| [Complexos](simplicial.qmd), linha 12 | Uma base finita também pode descrever um espaço com um número finito de vetores, como os exemplos sobre $\mathbb F_2$ do capítulo seguinte. | *“Two basis vectors describe every point in the real plane.”* |
| [Complexos](simplicial.qmd), linha 87 | A afirmação de infinitos pontos tem uma exceção logo no primeiro exemplo, o vértice. | *“A vertex realizes to one point. As soon as we include an edge, our finite list describes infinitely many points.”* |
| [Complexos](simplicial.qmd), linha 142 | O enunciado sobre famílias convexas é amplo demais. As bolas fechadas do exemplo permitem uma afirmação precisa. | *“For this finite family of closed Euclidean balls, the nerve theorem gives a homotopy equivalence between the Čech realization and the union of the balls.”* |
| [Nuvens](pointclouds.qmd), densidade | Escrever a soma sobre um conjunto de posições distintas entra em tensão com o exemplo de zeros repetidos. | *“For observations $x_1,\ldots,x_n$, use $s_h(x)=n^{-1}\sum_{j=1}^n K(d(x,x_j)/h)$. Each recorded observation contributes once, even when two locations coincide.”* |
| [Dígitos](digits.qmd), linha 58 | “Larger subsets improve the experiment” soa como promessa de melhora automática. | *“A larger training sample gives the classifier more examples. A larger test sample lets us estimate accuracy more precisely. Both require more computation.”* |
| [Resumo](summary.qmd), última seção | *Differentiable topology* costuma remeter à topologia diferencial. Aqui a frase trata de otimização. | *“Differentiable persistent homology lets us use topological summaries in an optimization objective.”* |

Enxugaria também o refrão sobre significância. A ressalva é importante. Uma vez estabelecida no capítulo 9, cada retorno pode exigir uma ação específica. Em séries, pedir que se simulem séries completas. Em Mapper, pedir os IDs que sustentam uma ligação. Em Target, pedir as classes perdidas apesar do ARI alto. Assim a prudência científica vira uma habilidade do leitor.

## Como saber se a próxima versão funcionou

Eu testaria três tarefas com estudantes que ainda não conhecem TDA. Deixaria o livro aberto. Observaria onde eles voltam no texto, o que copiam sem entender e a primeira pergunta que precisam fazer a outra pessoa.

1. **Depois do capítulo 7**, desenhar o código de barras do retângulo antes de executar Julia e explicar a saída `Inf` quando o cálculo para em 2,1.
2. **Depois do capítulo 11**, demonstrar uma aresta do Mapper com identificadores da tabela original e explicar como 150 registros geram 220 participações.
3. **Depois das aplicações**, escrever uma recomendação de cinco linhas sobre Target ou dígitos. Exigir uma comparação justa, um número com denominador, uma limitação e uma próxima verificação.

Para um trabalho final, entregaria o [Chainlink](clustering%20datasets/Chainlink.csv), que o leitor já viu no capítulo 6. A questão seria recuperar dois anéis entrelaçados sem consultar os rótulos durante a escolha dos parâmetros. O estudante entregaria uma previsão, uma comparação com um método clássico, uma análise de sensibilidade, uma tabela de contingência aberta apenas no fim e um parágrafo justificando a conclusão. A avaliação premiaria uma falha bem diagnosticada tanto quanto uma partição correta.

## Alcance da revisão

- Li as 31 páginas configuradas, incluindo a abertura das reproduções, os nove estudos, o encerramento e o material de consulta. Fiz a primeira passagem antes de consultar o [parecer anterior](editorial-review.md). Esta é uma leitura editorial simulando as dúvidas de um iniciante. Ainda falta observar alunos reais.
- Inspecionei os HTMLs locais em `docs/`. Conferi os destinos de 3.561 links locais, incluindo fragmentos HTML, sem encontrar alvos ausentes. Examinei nove páginas no navegador em larguras de 1.366 e 390 px e testei a mudança de estado dos dois controles. Não auditei todos os endereços externos.
- Executei os blocos Julia na ordem das páginas, com uma sessão limpa por capítulo, no ambiente disponível com Julia 1.12.5. Verifiquei os hashes dos seis pacotes congelados. Com uma thread, 14 dos 15 capítulos executáveis completaram a sequência de blocos visíveis, incluindo os recolhíveis. O capítulo 9 completou a sequência após restaurar os imports. Testei também duas threads, os quatro exercícios em anexo e as comparações adicionais descritas no parecer.
- O teste de código avalia a sequência dos cálculos em Julia. A inspeção visual usa o HTML já gerado. Não fiz uma instalação do zero, uma nova publicação do Quarto, uma auditoria independente dos artigos originais ou uma reexecução das nove reproduções. Os resultados dessas reproduções foram lidos como apresentados no livro.
