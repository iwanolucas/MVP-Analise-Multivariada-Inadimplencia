# Análise Multivariada de Dados Aplicada à Predição de Inadimplência

**Da análise descritiva à prescritiva em uma carteira de cartão de crédito**

**Autor:** Lucas Iwano
**Disciplina:** Machine Learning & Deep Learning — Universidade de Brasília
**Professor:** Prof. Dr. André Luiz Marques Serrano
**Base:** *Default of Credit Card Clients* — UCI Machine Learning Repository (ID 350)
**Ambiente:** Google Colab / Jupyter Notebook
**Referencial teórico:** HAIR Jr., J. F. et al. *Análise Multivariada de Dados*. Porto Alegre: Bookman.

---

## Resumo Executivo

Este trabalho aplica análise multivariada a uma carteira real de 30.000 clientes de cartão de crédito, percorrendo os três níveis de *analytics* — descritivo, preditivo e prescritivo — sobre uma única base.

**Principais resultados**

| Dimensão | Resultado |
|---|---|
| Estrutura latente | **2 fatores** governam 18 variáveis de comportamento (não 3, como hipotetizado) |
| Adequação da fatoração | KMO = **0,804**; Bartlett χ² = 560.018,7 (p ≈ 0) |
| Modelo preditivo | Random Forest — **AUC-ROC 0,7830** no teste |
| Redução dimensional | 3 escores retêm **96,2%** do AUC usando 85% menos dimensões |
| Segmentação | Cluster de **61,2%** de inadimplência isolado (2,8× a média) |
| Ganho prescritivo | Limiar ótimo 0,25 → **−23,7%** de perda vs. limiar padrão |

**Impacto.** A contribuição central não está no modelo preditivo, cujo desempenho é comparável ao da literatura publicada sobre esta base, mas na etapa prescritiva: **recalibrar o limiar de decisão segundo a estrutura de custos reduz a perda em 23,7% sem alterar o modelo**. É um ganho obtido inteiramente na tradução da probabilidade em decisão.

---

## Sumário

- [1. Descrição do Problema](#1-descrição-do-problema)
- [2. Sobre o Dataset](#2-sobre-o-dataset)
- [3. Hipóteses e Premissas](#3-hipóteses-e-premissas)
- [4. Metodologia](#4-metodologia)
- [5. Seção 2 do notebook — Limpeza dos dados](#5-seção-2-do-notebook--limpeza-dos-dados)
- [6. Seção 3 do notebook — Análise Descritiva](#6-seção-3-do-notebook--análise-descritiva)
- [7. Seção 4 do notebook — Análise Preditiva](#7-seção-4-do-notebook--análise-preditiva)
- [8. Seção 5 do notebook — Análise Prescritiva](#8-seção-5-do-notebook--análise-prescritiva)
- [9. Conclusões](#9-conclusões)
- [10. Limitações](#10-limitações)
- [11. Como executar](#11-como-executar)
- [12. Referências](#12-referências)

---

## 1. Descrição do Problema

A concessão de crédito rotativo é uma decisão sob incerteza: o emissor precisa decidir, **antes** do fato, quais clientes deixarão de pagar a fatura do mês seguinte. O erro tem custo assimétrico — não identificar um inadimplente custa o principal não recebido; restringir um bom pagador custa apenas a margem de juros que se deixa de ganhar.

O trabalho percorre os três níveis clássicos de *analytics*:

| Nível | Pergunta | Como é respondida aqui |
|---|---|---|
| **Descritivo** | O que aconteceu? | Estrutura latente das 20 variáveis quantitativas |
| **Preditivo** | O que vai acontecer? | Classificação supervisionada do risco individual |
| **Prescritivo** | O que devemos fazer? | Política de crédito que minimiza perda esperada |

O eixo metodológico é a **análise multivariada**. Em vez de examinar variáveis isoladamente, o trabalho trata a estrutura de covariância conjunta, aplicando Análise Fatorial, Análise de Componentes Principais, Análise de Agrupamentos e Análise Discriminante — e demonstrando que essas técnicas são, em essência, os mesmos algoritmos que a literatura de *machine learning* denomina aprendizado não-supervisionado e supervisionado.

## 2. Sobre o Dataset

Base doada ao UCI por I-Cheng Yeh (Chung Hua University, Taiwan). Registra o comportamento de pagamento de clientes de cartão de crédito em Taiwan entre **abril e setembro de 2005**.

| Característica | Detalhe |
|---|---|
| Registros | 30.000 clientes |
| Atributos | 24 preditores + 1 alvo |
| Alvo | `default payment next month` (1 = inadimplente) |
| Desbalanceamento | 22,1% de inadimplentes |
| Valores nulos | 0 |
| Moeda | Novo dólar taiwanês (NT$) |

**Blocos de variáveis**

| Bloco | Variáveis | Significado |
|---|---|---|
| Cadastrais | `LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | Limite de crédito e perfil demográfico |
| Histórico de atraso | `PAY_1` … `PAY_6` | Status de pagamento nos 6 meses |
| Faturas | `BILL_AMT1` … `BILL_AMT6` | Valor da fatura nos 6 meses |
| Pagamentos | `PAY_AMT1` … `PAY_AMT6` | Valor efetivamente pago nos 6 meses |

> **Nota de nomenclatura.** No arquivo original a coluna do mês mais recente chama-se `PAY_0`, quebrando a sequência `PAY_2`…`PAY_6`. Foi renomeada para `PAY_1` para tornar o bloco coerente.

## 3. Hipóteses e Premissas

**H1 — Existe estrutura latente.** As 18 variáveis de comportamento não são independentes: são manifestações de um número reduzido de fatores latentes não observáveis, plausivelmente *nível de endividamento* e *disciplina de pagamento*.

**H2 — A redução dimensional preserva a predição.** Modelos treinados sobre escores fatoriais devem alcançar desempenho comparável ao dos modelos sobre as variáveis originais.

**H3 — A inadimplência é heterogênea.** Existem segmentos identificáveis por técnicas não-supervisionadas cuja taxa de inadimplência diverge materialmente da média da carteira.

**Premissas econômicas** (usadas apenas na análise prescritiva):

| Premissa | Valor | Justificativa |
|---|---|---|
| *Loss Given Default* (LGD) | 65% do saldo | Perda líquida após recuperação de cobrança |
| Margem perdida ao restringir | 9% do saldo | ≈1,5% a.m. de juros rotativos sobre 6 meses |
| Exposição | `BILL_AMT1` truncada em zero | Última fatura conhecida como proxy de exposição |

Razão resultante: **7,2:1**. Errar por otimismo custa 7,2 vezes mais do que errar por conservadorismo — assimetria que torna o limiar padrão de 0,50 economicamente inadequado.

## 4. Metodologia

Estrutura **CRISP-DM**, com divisão estratificada **60/20/20** e validação cruzada estratificada de 5 *folds*.

| Conjunto | Registros | Uso |
|---|---|---|
| Treino | 17.979 | Ajuste dos modelos e validação cruzada |
| Validação | 5.993 | Seleção de modelo e calibração do limiar |
| Teste | 5.993 | Avaliação final, intocado até o fim |

**Controle de vazamento de informação.** O `StandardScaler` é ajustado **exclusivamente no treino** e aplicado aos demais conjuntos. A seleção de modelo e a calibração do limiar usam a **validação**; o conjunto de teste é usado uma única vez, na avaliação final.

Reprodutibilidade garantida por `RANDOM_STATE = 42` em todos os componentes estocásticos.

---

## 5. Seção 2 do notebook — Limpeza dos dados

A base não tem valores nulos, o que induz à conclusão apressada de que está limpa. **Não está.** A sujeira é de outra natureza: **categorias fora do dicionário de dados** — defeito que `isnull()` não detecta e que passa despercebido sem conferência contra a documentação oficial.

| Problema encontrado | Registros | Tratamento aplicado | Justificativa |
|---|---|---|---|
| `EDUCATION` com categorias 0, 5, 6 (não documentadas) | 345 | Reagrupados em 4 ("outros") | Descartá-los eliminaria clientes sem ganho analítico |
| `MARRIAGE` com categoria 0 (não documentada) | 54 | Reagrupada em 3 ("outros") | Idem |
| Duplicatas exatas | 35 | Removidas | Distorcem a validação cruzada |
| Coluna `ID` | — | Removida | Identificador não é preditor |
| `PAY_*` com códigos −2 e 0 | 17.496 | **Mantidos** | São estados reais de conta, não erro |
| `BILL_AMT*` negativos | 3.932 células | **Mantidos** | Representam saldo credor (pagamento a maior ou estorno) |

**Resultado:** 30.000 → **29.965 registros**.

**Sobre a decisão de manter os códigos −2 e 0.** A documentação do UCI define `PAY_*` como −1 = em dia e 1 a 9 = meses de atraso, sem mencionar −2 nem 0. A tentação é tratá-los como erro. A análise bivariada refuta essa leitura: as taxas de inadimplência de −2, −1 e 0 são de 13,2%, 16,8% e 12,8% — semelhantes entre si e todas bem abaixo da média de 22,1%. São contas sem atraso, provavelmente "sem consumo no período" (−2) e "rotativo em dia" (0). Descartá-las eliminaria mais de 17 mil registros válidos.

---

## 6. Seção 3 do notebook — Análise Descritiva

Apresentada em três níveis de profundidade crescente, para tornar explícito o que a abordagem multivariada acrescenta:

| Nível | Variáveis por vez | O que revela |
|---|---|---|
| Univariada | 1 | Forma da distribuição de cada variável isolada |
| Bivariada | 2 | Associação entre cada preditor e o alvo |
| **Multivariada** | **20 simultaneamente** | **Estrutura latente que gera as variáveis observadas** |

### 6.1 Univariada

Todas as variáveis monetárias são fortemente assimétricas à direita — `PAY_AMT1` chega a assimetria de **14,66**. A consequência é metodológica, não cosmética: a padronização torna-se obrigatória antes de PCA, Análise Fatorial e K-Means, todas sensíveis à escala.

### 6.2 Bivariada

O achado dominante está em `PAY_1`:

| `PAY_1` | Taxa de inadimplência |
|---|---|
| −2 / −1 / 0 (sem atraso) | 13,2% / 16,8% / 12,8% |
| 1 (um mês) | **34,0%** |
| 2 (dois meses) | **69,1%** |
| 3 (três meses) | **75,8%** |

A taxa quase triplica com um mês de atraso e ultrapassa 69% com dois. `PAY_1` é, isoladamente, o preditor mais informativo da base — o que a Seção 4 confirmaria quantitativamente.

### 6.3 Multivariada

#### Estrutura de blocos

| Bloco | Correlação média intra-bloco | Amplitude |
|---|---|---|
| `BILL_AMT1..6` (faturas) | **0,886** | 0,803 – 0,951 |
| `PAY_1..6` (atrasos) | 0,656 | 0,475 – 0,820 |
| `PAY_AMT1..6` (pagamentos) | 0,189 | 0,148 – 0,286 |

As seis faturas correlacionadas a 0,886 constituem **multicolinearidade extrema** — carregam praticamente a mesma informação. Em regressão múltipla isso inflaria os erros-padrão e tornaria os coeficientes instáveis. É exatamente o problema que a redução dimensional resolve.

#### Testes de adequação

| Teste | Resultado | Interpretação |
|---|---|---|
| Bartlett | χ² = 560.018,7; gl = 190; p ≈ 0 | H₀ rejeitada: a matriz difere de uma identidade |
| KMO | **0,804** | Adequação **boa** (> 0,80) |

Ambos implementados manualmente com `numpy`/`scipy`, dispensando o pacote `factor_analyzer`.

#### Quantos fatores extrair

| Componente | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Autovalor | 6,535 | 4,065 | 1,508 | 1,003 | 0,923 |
| Variância acumulada | 32,7% | 53,0% | 60,5% | 65,6% | 70,2% |

O critério de Kaiser aponta 4 componentes, mas o quarto autovalor (1,003) está na fronteira. O scree plot mostra o cotovelo entre o 3º e o 4º. Testadas as duas soluções, **retém-se a de 3 fatores** — na solução de 4, um fator é carregado por uma única variável (`PAY_AMT2`, carga 0,98). Um fator definido por uma só variável é um **fator singleton**, sinal clássico de sobre-extração: não representa construto latente algum, apenas isola a variância específica daquela variável.

#### Cargas fatoriais (rotação varimax)

| Fator | Variáveis | Cargas | Construto latente |
|---|---|---|---|
| **Fator 1** | `BILL_AMT1..6` | 0,91 – 0,96 | **Nível de endividamento** |
| **Fator 2** | `PAY_1..6` | 0,63 – 0,89 | **Histórico de inadimplência** |
| **Fator 3** | *(nenhuma carga > 0,50)* | — | Não identificado |

**O Fator 3 vazio é um achado, não uma falha.** As comunalidades mostram que `AGE` (0,010) e todo o bloco `PAY_AMT*` (0,042 a 0,130) praticamente não participam da estrutura latente comum: mais de 87% da variância dessas variáveis é específica, não compartilhada.

A leitura substantiva é economicamente plausível: **quanto o cliente deve** e **se ele costuma atrasar** são governados por fatores latentes estáveis, enquanto **quanto ele paga em um mês específico** é essencialmente idiossincrático — depende de liquidez pontual, não de traço estrutural. É a diferença entre um traço e um evento.

Isso **confirma parcialmente H1**: existem fatores latentes, mas são dois, não três.

> Nota: `LIMIT_BAL` carrega +0,35 no Fator 1 e −0,39 no Fator 2 — abaixo do limiar de 0,50, mas com sinais coerentes. Clientes com limite maior sustentam faturas maiores e atrasam menos: é a política de crédito do próprio emissor refletida nos dados.

#### Segmentação (K-Means sobre escores fatoriais)

A clusterização é feita sobre os **escores fatoriais**, não sobre as variáveis originais. A razão é técnica: o K-Means usa distância euclidiana, distorcida por variáveis redundantes — as seis faturas correlacionadas a 0,89 pesariam seis vezes na distância, dominando a solução. Os escores fatoriais são ortogonais por construção.

| *k* | Silhueta | Amplitude de risco |
|---|---|---|
| 2 | **0,486** | 0,029 |
| 3 | 0,352 | 0,102 |
| 4 | 0,378 | 0,100 |
| **5** | 0,386 | **0,445** |
| 6 | 0,398 | 0,539 |
| 7 | 0,401 | 0,542 |

**Sobre a escolha de k = 5.** A silhueta isolada apontaria k = 2 — solução geometricamente limpa e operacionalmente inútil, com amplitude de risco de apenas 0,029. É o caso clássico em que o melhor critério estatístico produz a pior segmentação de negócio.

A amplitude de risco tem salto abrupto exatamente em k = 5: de 0,100 para 0,445. Acima disso os ganhos são incrementais e a silhueta varia pouco, enquanto o número de políticas a manter cresce. **Retém-se k = 5 por parcimônia — é o menor k que captura o segmento de alto risco.** k = 6 e k = 7 são estatisticamente superiores, mas fragmentam a carteira sem produzir política operacional adicional distinta.

**Perfil dos segmentos**

| Cluster | Clientes | % carteira | Inadimplência | Limite médio | Fatura média |
|---|---|---|---|---|---|
| **0** | 2.698 | 9,0% | **61,2%** | NT$ 76.231 | NT$ 36.094 |
| 1 | 14.188 | 47,3% | 19,5% | NT$ 122.817 | NT$ 42.413 |
| 2 | 2.853 | 9,5% | 17,6% | NT$ 273.028 | NT$ 182.524 |
| 3 | 1.229 | 4,1% | 17,2% | NT$ 256.444 | NT$ 198.308 |
| 4 | 8.997 | 30,0% | 16,7% | NT$ 219.527 | NT$ 8.124 |

O Cluster 0 concentra **61,2% de inadimplência com apenas 9,0% dos clientes** — 2,8× a média da carteira. **H3 confirmada.**

---

## 7. Seção 4 do notebook — Análise Preditiva

Quatro algoritmos, deliberadamente simples e interpretáveis — interpretabilidade é requisito regulatório em crédito.

**A ponte com a análise multivariada.** Dois dos quatro modelos constam do Hair como estatística multivariada clássica:

| Nome no Hair | Nome em machine learning |
|---|---|
| Regressão Logística | `LogisticRegression` |
| **Análise Discriminante** | `LinearDiscriminantAnalysis` |
| — | `DecisionTreeClassifier` |
| — | `RandomForestClassifier` |

São o mesmo objeto matemático sob dois vocabulários.

### 7.1 Teste da hipótese H2 — validação cruzada 5-fold (AUC-ROC)

| Modelo | 20 variáveis originais | 3 escores fatoriais | Retenção |
|---|---|---|---|
| Regressão Logística | 0,7235 ±0,007 | 0,6680 ±0,014 | 92,3% |
| Análise Discriminante (LDA) | 0,7160 ±0,007 | 0,6670 ±0,014 | 93,1% |
| Árvore de Decisão | 0,7538 ±0,004 | 0,7373 ±0,011 | **97,8%** |
| **Random Forest** | **0,7798 ±0,007** | 0,7501 ±0,010 | 96,2% |

**H2 confirmada.** Três escores substituem 20 variáveis — redução de 85% na dimensionalidade — com perda inferior a 4 pontos percentuais de AUC no melhor modelo.

A perda existe e é sistematicamente maior nos modelos lineares (7,7% na Regressão Logística contra 2,2% na Árvore): eles não conseguem recuperar as interações que a variância específica descartada pela fatoração continha.

### 7.2 Seleção e avaliação final

Seleção pelo maior AUC-ROC na **validação** (não no teste):

| Modelo | AUC | F1 | Recall | Precisão |
|---|---|---|---|---|
| Regressão Logística | 0,7296 | 0,4844 | 0,6659 | 0,3806 |
| Análise Discriminante (LDA) | 0,7241 | 0,3779 | 0,2579 | 0,7066 |
| Árvore de Decisão | 0,7423 | 0,5050 | 0,5928 | 0,4398 |
| **Random Forest** | **0,7659** | 0,5239 | 0,5784 | 0,4788 |

**Desempenho final no conjunto de teste — Random Forest**

| Métrica | Valor |
|---|---|
| AUC-ROC | **0,7830** |
| F1-Score | 0,5310 |
| Recall | 0,5905 |
| Precisão | 0,4824 |
| Acurácia | 0,77 |

### 7.3 Importância das variáveis

| Variável | Importância |
|---|---|
| `PAY_1` | **0,2401** |
| `PAY_2` | 0,0989 |
| `PAY_3` | 0,0617 |
| `PAY_4` | 0,0547 |
| `PAY_AMT1` | 0,0526 |

`PAY_1` domina com folga, confirmando quantitativamente o que a análise bivariada já sugerira.

---

## 8. Seção 5 do notebook — Análise Prescritiva

Uma probabilidade prevista não é, por si só, uma decisão. Para transformá-la em ação é preciso acoplar ao modelo a **estrutura de custos** do problema. Cada recomendação abaixo é derivada quantitativamente do modelo, não de opinião.

### 8.1 Recomendação 1 — O limiar de 0,50 é economicamente errado

O limiar padrão pressupõe que errar para mais e errar para menos custam o mesmo. Em crédito isso é falso:

- **Falso negativo** (prever adimplente, cliente inadimple) → perde-se o principal: **65%** do saldo
- **Falso positivo** (prever inadimplente, cliente pagaria) → perde-se a margem: **9%** do saldo

Limiar calibrado na validação, aplicado ao teste: **0,25**.

| Política | Custo no teste | Variação |
|---|---|---|
| Sem modelo (não agir) | NT$ 42.934.750 | — |
| Limiar padrão 0,50 | NT$ 22.466.160 | −47,7% |
| **Limiar ótimo 0,25** | **NT$ 17.133.511** | **−60,1%** |

**Economia vs. limiar 0,50: NT$ 5.332.649 (23,7%)** — obtida apenas recalibrando o corte, sem trocar de modelo.

### 8.2 Recomendação 2 — Política diferenciada por segmento

Valores apurados no **conjunto de teste** (5.993 clientes) — por isso divergem levemente do perfil da carteira completa apresentado na Seção 6.3.

| Cluster | % carteira | % da perda | Inadimplência | Exposição média | Concentração | Política |
|---|---|---|---|---|---|---|
| 2 | 9,6% | **33,0%** | 17,2% | NT$ 183.136 | 3,44× | **Monitoramento** |
| 1 | 47,1% | 30,7% | 19,6% | NT$ 42.248 | 0,65× | Padrão |
| 0 | 8,8% | 17,3% | **61,1%** | NT$ 34.898 | 1,96× | **Contenção** |
| 3 | 4,0% | 16,4% | 19,2% | NT$ 204.932 | **4,09×** | **Monitoramento** |
| 4 | 30,5% | 2,7% | 16,6% | NT$ 8.671 | 0,09× | **Expansão** |

O achado operacional é a existência de **dois perfis de perda distintos exigindo tratamentos opostos**:

- **Cluster 0 — alta frequência, baixa severidade.** 61,1% de inadimplência, mas exposição média de apenas NT$ 34.898. Ação: contenção — bloquear aumento de limite, exigir regularização antes de nova compra, cobrança preventiva.
- **Clusters 2 e 3 — baixa frequência, alta severidade.** Inadimplência próxima da média, mas exposição de NT$ 183 mil a NT$ 205 mil. Juntos são 13,6% da carteira e **49,3% da perda**. Ação: monitoramento individual e alerta antecipado de deterioração.
- **Cluster 4 — subutilizado.** 30,5% da carteira e apenas 2,7% da perda. Candidato natural a aumento de limite.

Tratar esses grupos com a mesma política é o erro que a segmentação multivariada evita.

### 8.3 Recomendação 3 — Alocação sob restrição de capacidade

Nenhuma operação revisa 100% da carteira. Ordenando por risco previsto:

| % revisado | Contas | Inadimplentes capturados | % dos inadimplentes | Perda endereçada |
|---|---|---|---|---|
| 5% | 299 | 230 | 17,4% | NT$ 7.217.911 |
| 10% | 599 | 417 | 31,5% | NT$ 14.822.415 |
| **20%** | **1.198** | **667** | **50,3%** | **NT$ 21.229.190** |
| 30% | 1.797 | 824 | 62,1% | NT$ 23.293.829 |
| 50% | 2.996 | 1.052 | 79,3% | NT$ 29.228.227 |

Com capacidade para revisar 20% da carteira, a priorização por risco captura **metade dos inadimplentes** — **2,5× melhor que seleção aleatória**.

### 8.4 Recomendação 4 — Simulação contrafactual

Alterando `PAY_1` para 0 (atraso regularizado) e reavaliando a probabilidade:

| `PAY_1` original | Fatura | Risco antes | Risco depois | Redução |
|---|---|---|---|---|
| 2 | NT$ 20.091 | 0,878 | 0,673 | 23,4% |
| 2 | NT$ 75.249 | 0,770 | 0,166 | 78,5% |
| 3 | NT$ 160.596 | 0,880 | 0,558 | 36,6% |
| 2 | NT$ 26.042 | 0,872 | 0,713 | 18,2% |
| 3 | NT$ 1.950 | 0,916 | 0,665 | 27,4% |

Redução média de **36,8%** no risco previsto. Para clientes do segmento de contenção, a ação de maior retorno é a renegociação que zere o atraso corrente — não o aumento de provisão. O efeito é mensurável e permite priorizar a régua de cobrança por impacto esperado.

---

## 9. Conclusões

**Descritiva.** A estrutura de covariância das 20 variáveis quantitativas é governada por **dois fatores latentes**, não vinte dimensões independentes: *nível de endividamento* (cargas 0,91–0,96) e *histórico de inadimplência* (0,63–0,89). O bloco de valores pagos não se organiza sob fator comum — comunalidades entre 0,042 e 0,130 — indicando que o quanto se paga em um mês é evento idiossincrático, não traço estrutural.

**Preditiva.** Random Forest alcançou AUC-ROC de **0,7830** no teste. A hipótese H2 foi confirmada: 3 escores fatoriais recuperam **96,2%** do AUC obtido com 20 variáveis, reduzindo a dimensionalidade em 85%.

**Prescritiva.** Incorporar a assimetria de custos (7,2:1) desloca o limiar ótimo de 0,50 para **0,25**, reduzindo a perda em **23,7%** — sem trocar de modelo, apenas recalibrando a decisão.

### Verificação das hipóteses

| Hipótese | Situação | Evidência |
|---|---|---|
| **H1** — existem fatores latentes | **Parcialmente confirmada** | Dois fatores, não três; `PAY_AMT*` sem estrutura comum |
| **H2** — redução preserva predição | **Confirmada** | 0,7501 com 3 escores vs. 0,7798 com 20 variáveis |
| **H3** — segmentos de risco distinto | **Confirmada** | Amplitude de 16,7% a 61,2% entre clusters |

---

## 10. Limitações

1. **Recorte temporal.** Dados de abril–setembro de 2005, em Taiwan. O comportamento de crédito é sensível a ciclo econômico e marco regulatório; a transposição para outro contexto exige recalibração.
2. **Premissas econômicas.** LGD de 65% e margem de 9% são estimativas razoáveis, não valores auditados. As conclusões qualitativas (limiar abaixo de 0,50, priorização por risco) são robustas à variação desses parâmetros; os valores monetários absolutos, não.
3. **Exposição aproximada.** `BILL_AMT1` é proxy da exposição no momento do default, não o saldo efetivo na data.
4. **Ausência de validação temporal.** A divisão é aleatória, não cronológica. Em produção, a validação correta seria *out-of-time*.
5. **Causalidade.** A simulação contrafactual mede associação condicional no modelo, não efeito causal. Não se pode afirmar que regularizar o atraso *causa* redução de risco — apenas que clientes sem atraso apresentam risco menor sob o modelo ajustado.

---

## 11. Como executar

### Google Colab (recomendado)

1. Abrir `MVP_Analise_Multivariada_Inadimplencia.ipynb` no Colab
2. `Ambiente de execução` → `Executar tudo`

Não há dependências além das que o Colab já traz. **Não é necessário fazer upload de arquivo nem configurar chave de API** — a base é lida diretamente da URL oficial do UCI dentro do notebook.

### Local

```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn xlrd
jupyter notebook MVP_Analise_Multivariada_Inadimplencia.ipynb
```

O pacote `xlrd` é necessário porque o UCI distribui a base em formato `.xls` legado.

### Reprodutibilidade

Todos os componentes estocásticos usam `RANDOM_STATE = 42`. Qualquer execução reproduz exatamente os números deste README. O notebook está versionado **com as saídas embutidas** — 34 células de código, 15 gráficos.

### Estrutura do repositório

```
.
├── MVP_Analise_Multivariada_Inadimplencia.ipynb   # notebook completo, executado
└── README.md                                       # este documento
```

---

## 12. Referências

- HAIR Jr., J. F.; BLACK, W. C.; BABIN, B. J.; ANDERSON, R. E. **Análise Multivariada de Dados**. Porto Alegre: Bookman.
- YEH, I. C.; LIEN, C. H. The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. **Expert Systems with Applications**, v. 36, n. 2, p. 2473–2480, 2009.
- UCI Machine Learning Repository — *Default of Credit Card Clients Dataset* (ID 350). Disponível em: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- KAISER, H. F. An index of factorial simplicity. **Psychometrika**, v. 39, n. 1, p. 31–36, 1974.
