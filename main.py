import numpy as np
import matplotlib.pyplot as plt
from collections import deque

# ==============================================================================
# 1. PARÂMETROS DA SIMULAÇÃO (REGIME CRÍTICO: f << p << 1)
# ==============================================================================
L = 128                 # Dimensão da grade (128x128 células)
PASSOS_TRANSIENTE = 500 # Passos descartados para o sistema atingir o estado crítico
PASSOS_COLETA = 3500    # Passos válidos para coleta estatística
P_CRESCIMENTO = 0.02    # Probabilidade p de nascer árvore em solo vazio
F_RAIO = 0.0001         # Probabilidade f de queda de raio (f/p = 0.005)
SEED = 42               # Semente para reprodutibilidade científica

# Estados das células
VAZIO, ARVORE, FOGO = 0, 1, 2

# ==============================================================================
# 2. FUNÇÃO AUXILIAR: PROPAGAÇÃO COMPLETA DE UM INCÊNDIO (BFS / PERCOLAÇÃO)
# ==============================================================================
def propagar_incendio(grade, linha_ini, col_ini, L):
    """
    Propaga o fogo a partir de (linha_ini, col_ini) na vizinhança de Von Neumann
    até extinguir todo o cluster conectado, retornando a área queimada (s).
    """
    fila = deque([(linha_ini, col_ini)])
    grade[linha_ini, col_ini] = VAZIO
    area_queimada = 1
    
    # Deslocamentos: Norte, Sul, Leste, Oeste (Vizinhança de Von Neumann)
    vizinhos = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    
    while fila:
        r, c = fila.popleft()
        for dr, dc in vizinhos:
            nr, nc = (r + dr) % L, (c + dc) % L  # Condições de contorno periódicas
            if grade[nr, nc] == ARVORE:
                grade[nr, nc] = VAZIO
                area_queimada += 1
                fila.append((nr, nc))
                
    return area_queimada

# ==============================================================================
# 3. EXECUÇÃO DO AUTÔMATO CELULAR DROSSEL-SCHWABL
# ==============================================================================
np.random.seed(SEED)
grade = np.random.choice([VAZIO, ARVORE], size=(L, L), p=[0.5, 0.5])

historico_densidade = []
tamanhos_eventos = []
snapshot_critico = None

total_passos = PASSOS_TRANSIENTE + PASSOS_COLETA

for t in range(total_passos):
    # Passo A: Crescimento estocástico de novas árvores em células vazias
    rand_cresc = np.random.rand(L, L)
    grade[(grade == VAZIO) & (rand_cresc < P_CRESCIMENTO)] = ARVORE
    
    # Passo B: Queda de raios em células com árvores
    rand_raio = np.random.rand(L, L)
    raios_pos = np.argwhere((grade == ARVORE) & (rand_raio < F_RAIO))
    
    for r, c in raios_pos:
        if grade[r, c] == ARVORE:  # Verifica se ainda não foi consumida por raio anterior
            tamanho_fogo = propagar_incendio(grade, r, c, L)
            if t >= PASSOS_TRANSIENTE:
                tamanhos_eventos.append(tamanho_fogo)
                
    historico_densidade.append(np.mean(grade == ARVORE))
    
    if t == total_passos - 1:
        snapshot_critico = grade.copy()

# ==============================================================================
# 4. ANÁLISE ESTATÍSTICA (LEI DE POTÊNCIA LOG-LOG)
# ==============================================================================
tamanhos_eventos = np.array(tamanhos_eventos)

# Binning logarítmico para reduzir ruído na cauda da distribuição
bins = np.logspace(0, np.log10(tamanhos_eventos.max()), num=20)
contagens, bordas = np.histogram(tamanhos_eventos, bins=bins, density=True)
centros_bins = np.sqrt(bordas[:-1] * bordas[1:])

# Filtra bins válidos (não vazios e antes do corte de tamanho finito da grade)
mascara_valida = (contagens > 0) & (centros_bins < (L * L) * 0.25)
log_s = np.log10(centros_bins[mascara_valida])
log_p = np.log10(contagens[mascara_valida])

# Regressão linear no espaço log-log: log(P(s)) = -tau * log(s) + C
coef = np.polyfit(log_s, log_p, 1)
tau_estimado = -coef[0]
ajuste_y = 10 ** (coef[1] + coef[0] * log_s)

# ==============================================================================
# 5. GERAÇÃO DA FIGURA MULTI-PAINEL (PADRÃO SCIENTIFIC REPORTS)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

# Painel A: Configuração Espacial no Estado Crítico
axes[0].imshow(snapshot_critico, cmap='YlGn', vmin=0, vmax=1)
axes[0].set_title(f'A. Configuração Espacial (t = {total_passos})', fontweight='bold')
axes[0].axis('off')

# Painel B: Série Temporal da Densidade Florestal
axes[1].plot(historico_densidade, color='#1e8449', linewidth=0.9)
axes[1].axvline(PASSOS_TRANSIENTE, color='#c0392b', linestyle='--', label='Fim do Transiente')
axes[1].set_title('B. Criticalidade Auto-Organizada (SOC)', fontweight='bold')
axes[1].set_xlabel('Passos de Tempo (t)')
axes[1].set_ylabel('Densidade de Árvores (ρ)')
axes[1].legend()
axes[1].grid(alpha=0.25)

# Painel C: Distribuição de Tamanho dos Incêndios (Lei de Potência)
axes[2].loglog(centros_bins[mascara_valida], contagens[mascara_valida], 'o', 
               color='#d35400', label='Dados Simulados')
axes[2].loglog(centros_bins[mascara_valida], ajuste_y, '--', color='#2c3e50', 
               linewidth=2, label=f'Lei de Potência (τ ≈ {tau_estimado:.2f})')
axes[2].set_title('C. Distribuição de Frequência-Área', fontweight='bold')
axes[2].set_xlabel('Tamanho do Incêndio, s (células)')
axes[2].set_ylabel('Densidade de Probabilidade, P(s)')
axes[2].legend()
axes[2].grid(True, which="both", ls="-", alpha=0.2)

plt.tight_layout()
plt.savefig('figura1_drossel_schwabl.png', dpi=300)
plt.show()

print(f"Total de incêndios registrados: {len(tamanhos_eventos)}")
print(f"Densidade média estacionária: {np.mean(historico_densidade[PASSOS_TRANSIENTE:]):.3f}")
print(f"Expoente crítico estimado (tau): {tau_estimado:.3f}")