prompt  
  
Crie um mini-projeto reprodutível sobre o modelo de incêndios florestais de Drossel-Schwabl, com um script Python (numpy + matplotlib) e um artigo curto em português (ABNT).

Modelo: grade L×L toroidal (L=128), vizinhança de Von Neumann, p=0,02 (crescimento), f=0,0001 (raio). Cada raio queima por BFS, instantaneamente, todo o aglomerado conectado.

Código:

1\. 10 ou mais sementes independentes, com transiente descartado.

2\. Estime o expoente τ da distribuição de tamanhos por máxima verossimilhança discreta truncada. Reporte média ± desvio entre réplicas e uma tabela de sensibilidade à faixa de ajuste.

3\. Compare L = 64, 128 e 256.

4\. Teste a supressão: apague incêndios com s ≤ limiar (100, 300, 1000, 3000) e meça a densidade, a área queimada total e a fração da área em incêndios com s ≥ L²/4.

5\. Gere 2 figuras (densidade e P(s) log-log; efeito da supressão) e imprima no console todos os números que o artigo citará.

Artigo (Resumo, Introdução, Metodologia, Resultados, Limitações, Conclusão, Referências):

\- Use apenas números impressos pelo código, sem placeholders.

\- Descreva exatamente o que o código faz.

\- Compare seu τ com a literatura (a distribuição de incêndios tem expoente τ\_a − 1, com τ\_a ≈ 2,15) e trate-o como expoente efetivo.

\- Se um resultado contrariar a hipótese, reescreva a hipótese.

\- Não afirme "criticalidade confirmada" ou "N ordens de grandeza" sem checar nos dados.

\- Cite só referências verificadas (Bak et al. 1987; Drossel e Schwabl 1992; Clar et al. 1996; Grassberger 2002; Clauset et al. 2009) e só para o que elas tratam.

\- Deixe a URL do GitHub como placeholder.

Ao final, releia estes critérios e liste o que não conseguiu verificar.