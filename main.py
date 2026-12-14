"""
Autômato celular de Drossel-Schwabl (incêndios florestais) em grade toroidal.

Experimentos:
  1. Caso base: densidade estacionária e distribuição de tamanhos de incêndio,
     com várias sementes independentes e incerteza no expoente tau.
  2. Efeito de tamanho finito: mesmo p e f em grades de lados diferentes.
  3. Supressão de incêndios pequenos: raios que atingem aglomerados com
     tamanho <= limiar são apagados antes de queimar (varredura de limiares).

Modelo: o fogo se propaga instantaneamente (BFS) em relação ao crescimento,
o que equivale ao limite f/p -> 0 da separação de escalas de tempo.

Dependências: numpy, matplotlib (versões usadas: ver bloco final de saída).
"""
import sys
import time
from collections import deque

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# ==============================================================================
# 1. PARÂMETROS
# ==============================================================================
L = 128                  # Lado da grade principal (L x L)
PASSOS_TRANSIENTE = 500  # Passos descartados antes da coleta
PASSOS_COLETA = 3500     # Passos usados na estatística
P_CRESCIMENTO = 0.02     # p: probabilidade de nascer árvore em sítio vazio
F_RAIO = 0.0001          # f: probabilidade de raio por árvore por passo (f/p = 0,005)
SEED = 42                # Semente base; réplicas usam SEED, SEED+1, ...
N_SEMENTES = 10          # Réplicas independentes do caso base
DENSIDADE_INICIAL = 0.5  # Fração inicial de sítios ocupados

# Faixa de tamanhos usada no ajuste da lei de potência (em células)
S_MIN_AJUSTE = 10
S_MAX_AJUSTE = 1000

# Experimento de tamanho finito
TAMANHOS_L = (64, 128, 256)
N_SEMENTES_L = 5

# Experimento de supressão: incêndios com s <= limiar são apagados
LIMIARES_SUPRESSAO = (100, 300, 1000, 3000)
LIMIAR_DESTAQUE = 1000   # Limiar mostrado na série temporal da Figura 2A
N_SEMENTES_SUPRESSAO = 8 # Usa as mesmas sementes do caso base (SEED..SEED+7)

VAZIO, ARVORE, FOGO = 0, 1, 2
VIZINHOS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # Von Neumann


# ==============================================================================
# 2. SIMULAÇÃO
# ==============================================================================
def propagar_incendio(grade, r0, c0, lado, limiar_supressao=0):
    """
    BFS a partir de (r0, c0) sobre o aglomerado de árvores conectado
    (vizinhança de Von Neumann, contorno periódico).

    As células alcançadas são marcadas como FOGO durante a busca. Se o
    aglomerado tem mais de `limiar_supressao` células, todas viram VAZIO
    (queimou). Caso contrário, o fogo é apagado e elas voltam a ARVORE.

    Retorna (area, queimou).
    """
    grade[r0, c0] = FOGO
    fila = deque([(r0, c0)])
    celulas = [(r0, c0)]
    while fila:
        r, c = fila.popleft()
        for dr, dc in VIZINHOS:
            nr, nc = (r + dr) % lado, (c + dc) % lado
            if grade[nr, nc] == ARVORE:
                grade[nr, nc] = FOGO
                fila.append((nr, nc))
                celulas.append((nr, nc))
    area = len(celulas)
    rr, cc = zip(*celulas)
    queimou = area > limiar_supressao
    grade[rr, cc] = VAZIO if queimou else ARVORE
    return area, queimou


def simular(lado, p, f, seed, transiente, coleta, limiar_supressao=0):
    """
    Executa uma réplica. Em cada passo: (1) crescimento, (2) raios.
    Os raios seguem o processo binomial equivalente: o número de raios no
    passo é Binomial(n_árvores, f) e os alvos são sorteados entre as árvores.

    Retorna dict com densidade[t], eventos (tamanhos dos incêndios que
    queimaram após o transiente), n_suprimidos e o snapshot final.
    """
    rng = np.random.default_rng(seed)
    grade = (rng.random((lado, lado)) < DENSIDADE_INICIAL).astype(np.int8)

    densidade = np.empty(transiente + coleta)
    eventos = []
    n_suprimidos = 0

    for t in range(transiente + coleta):
        nasce = (grade == VAZIO) & (rng.random((lado, lado)) < p)
        grade[nasce] = ARVORE

        arvores = np.flatnonzero(grade == ARVORE)
        n_raios = rng.binomial(arvores.size, f)
        if n_raios:
            for idx in rng.choice(arvores, size=n_raios, replace=False):
                r, c = divmod(int(idx), lado)
                if grade[r, c] != ARVORE:  # já consumida por raio anterior no passo
                    continue
                area, queimou = propagar_incendio(grade, r, c, lado, limiar_supressao)
                if t >= transiente:
                    if queimou:
                        eventos.append(area)
                    else:
                        n_suprimidos += 1

        densidade[t] = np.mean(grade == ARVORE)

    return {
        "densidade": densidade,
        "eventos": np.array(eventos, dtype=np.int64),
        "n_suprimidos": n_suprimidos,
        "snapshot": grade.copy(),
    }


# ==============================================================================
# 3. ESTATÍSTICA
# ==============================================================================
def pdf_log_inteira(eventos, n_bins=20):
    """
    PDF empírica P(s) com bins logarítmicos de bordas inteiras.
    Cada bin [a, b) contém os inteiros a..b-1 e a densidade é
    contagem / (N * largura), o que evita o viés de bins mais estreitos
    que 1 em dados discretos. O centro é a média geométrica dos extremos.
    """
    s_max = int(eventos.max())
    bordas = np.unique(np.floor(np.logspace(0, np.log10(s_max + 1), n_bins + 1)).astype(int))
    bordas[-1] = s_max + 1
    contagens, _ = np.histogram(eventos, bins=bordas)
    larguras = np.diff(bordas)
    pdf = contagens / (eventos.size * larguras)
    centros = np.sqrt(bordas[:-1] * (bordas[1:] - 1.0))
    ok = contagens > 0
    return centros[ok], pdf[ok]


def tau_mle(eventos, s_min, s_max):
    """
    Estimador de máxima verossimilhança do expoente de uma lei de potência
    discreta truncada, P(s) = s^-tau / Z(tau), para s inteiro em [s_min, s_max].
    Retorna (tau, n_eventos_usados).
    """
    s = eventos[(eventos >= s_min) & (eventos <= s_max)]
    if s.size < 30:
        return np.nan, s.size
    grade_s = np.arange(s_min, s_max + 1, dtype=float)
    soma_log = np.log(s).sum()

    def log_veross(tau):
        return -tau * soma_log - s.size * np.log(np.sum(grade_s ** -tau))

    taus = np.linspace(0.5, 3.0, 501)
    tau0 = taus[np.argmax([log_veross(x) for x in taus])]
    taus = np.linspace(tau0 - 0.01, tau0 + 0.01, 201)
    return taus[np.argmax([log_veross(x) for x in taus])], s.size


def tau_mqo(eventos, s_min, s_max, n_bins=20):
    """Regressão por mínimos quadrados no log-log da PDF com bins inteiros."""
    centros, pdf = pdf_log_inteira(eventos, n_bins)
    m = (centros >= s_min) & (centros <= s_max)
    return -np.polyfit(np.log10(centros[m]), np.log10(pdf[m]), 1)[0]


def resumo_tau(lista_eventos, s_min=S_MIN_AJUSTE, s_max=S_MAX_AJUSTE):
    """tau por réplica (MLE) -> média, desvio-padrão amostral e tau do conjunto."""
    por_replica = np.array([tau_mle(e, s_min, s_max)[0] for e in lista_eventos])
    conjunto, _ = tau_mle(np.concatenate(lista_eventos), s_min, s_max)
    return np.nanmean(por_replica), np.nanstd(por_replica, ddof=1), conjunto


# ==============================================================================
# 4. EXPERIMENTOS
# ==============================================================================
def experimento_base():
    sementes = [SEED + i for i in range(N_SEMENTES)]
    return [simular(L, P_CRESCIMENTO, F_RAIO, s, PASSOS_TRANSIENTE, PASSOS_COLETA)
            for s in sementes]


def experimento_tamanho_finito():
    linhas = []
    for lado in TAMANHOS_L:
        if lado == L:
            continue
        rodadas = [simular(lado, P_CRESCIMENTO, F_RAIO, SEED + i,
                           PASSOS_TRANSIENTE, PASSOS_COLETA)
                   for i in range(N_SEMENTES_L)]
        linhas.append((lado, rodadas))
    return linhas


def experimento_supressao():
    """Retorna {limiar: [réplicas]} para cada limiar de LIMIARES_SUPRESSAO."""
    sementes = [SEED + i for i in range(N_SEMENTES_SUPRESSAO)]
    return {lim: [simular(L, P_CRESCIMENTO, F_RAIO, s, PASSOS_TRANSIENTE, PASSOS_COLETA,
                          limiar_supressao=lim) for s in sementes]
            for lim in LIMIARES_SUPRESSAO}


def metricas(rodadas, lado):
    """Métricas agregadas de um conjunto de réplicas."""
    dens = np.array([r["densidade"][PASSOS_TRANSIENTE:].mean() for r in rodadas])
    desv = np.array([r["densidade"][PASSOS_TRANSIENTE:].std() for r in rodadas])
    grandes = lado * lado / 4
    n_grandes = np.array([(r["eventos"] >= grandes).sum() for r in rodadas])
    area_total = np.array([r["eventos"].sum() for r in rodadas], dtype=float)
    area_grandes = np.array([r["eventos"][r["eventos"] >= grandes].sum() for r in rodadas],
                            dtype=float)
    return {
        "dens_media": dens.mean(), "dens_dp_replicas": dens.std(ddof=1) if len(dens) > 1 else 0.0,
        "dens_flutuacao": desv.mean(),
        "n_eventos": np.mean([r["eventos"].size for r in rodadas]),
        "s_max": np.mean([r["eventos"].max() for r in rodadas]),
        "area_total": area_total.mean(),
        "n_grandes": n_grandes.mean(),
        "n_grandes_dp": n_grandes.std(ddof=1) if len(n_grandes) > 1 else 0.0,
        "frac_area_grandes": np.mean(area_grandes / area_total),
        "frac_area_grandes_dp": (np.std(area_grandes / area_total, ddof=1)
                                 if len(n_grandes) > 1 else 0.0),
        "n_suprimidos": np.mean([r["n_suprimidos"] for r in rodadas]),
    }


# ==============================================================================
# 5. FIGURAS
# ==============================================================================
def figura_1(base, tau_info):
    """Figura 1: (A) snapshot, (B) densidade, (C) P(s) agregada e ajuste MLE."""
    ref = base[0]
    todos = np.concatenate([r["eventos"] for r in base])
    tau, n_usados = tau_mle(todos, S_MIN_AJUSTE, S_MAX_AJUSTE)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    total = PASSOS_TRANSIENTE + PASSOS_COLETA

    axes[0].imshow(ref["snapshot"], cmap="YlGn", vmin=0, vmax=1)
    axes[0].set_title(f"A. Configuração espacial (t = {total}, semente {SEED})",
                      fontweight="bold")
    axes[0].axis("off")

    axes[1].plot(ref["densidade"], color="#1e8449", linewidth=0.9)
    axes[1].axvline(PASSOS_TRANSIENTE, color="#c0392b", linestyle="--", label="Fim do transiente")
    axes[1].axhline(tau_info["dens_media"], color="#2c3e50", linestyle=":",
                    label=f"Média = {tau_info['dens_media']:.3f}")
    axes[1].set_title("B. Densidade de árvores", fontweight="bold")
    axes[1].set_xlabel("Passos de tempo (t)")
    axes[1].set_ylabel("Densidade de árvores (ρ)")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    centros, pdf = pdf_log_inteira(todos)
    axes[2].loglog(centros, pdf, "o", color="#d35400",
                   label=f"Simulação ({len(base)} réplicas)")
    s_ref = np.arange(S_MIN_AJUSTE, S_MAX_AJUSTE + 1, dtype=float)
    fracao = n_usados / todos.size
    linha = fracao * s_ref ** -tau / np.sum(s_ref ** -tau)
    axes[2].loglog(s_ref, linha, "--", color="#2c3e50", linewidth=2,
                   label=f"Lei de potência (τ = {tau:.2f})")
    axes[2].axvspan(S_MIN_AJUSTE, S_MAX_AJUSTE, color="gray", alpha=0.08,
                    label="Faixa de ajuste")
    axes[2].set_title("C. Distribuição de tamanhos dos incêndios", fontweight="bold")
    axes[2].set_xlabel("Tamanho do incêndio, s (células)")
    axes[2].set_ylabel("Densidade de probabilidade, P(s)")
    axes[2].legend()
    axes[2].grid(True, which="both", ls="-", alpha=0.2)

    plt.tight_layout()
    plt.savefig("figura1_drossel_schwabl.png", dpi=300)
    plt.close(fig)


def figura_2(base, supressao):
    """
    Figura 2: efeito da supressão. (A) densidade no tempo, (B) distribuição de
    tamanhos por limiar, (C) incêndios grandes e fração da área queimada por
    eles em função do limiar.
    """
    n = N_SEMENTES_SUPRESSAO
    cores = ["#1e8449", "#2980b9", "#8e44ad", "#d35400", "#c0392b"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].plot(base[0]["densidade"], color=cores[0], linewidth=0.9, label="Sem supressão")
    axes[0].plot(supressao[LIMIAR_DESTAQUE][0]["densidade"], color=cores[4], linewidth=0.9,
                 label=f"Supressão (s ≤ {LIMIAR_DESTAQUE})")
    axes[0].axhline(0.5927, color="k", linestyle=":", label="Limiar de percolação")
    axes[0].axvline(PASSOS_TRANSIENTE, color="gray", linestyle="--")
    axes[0].set_title(f"A. Densidade de árvores (semente {SEED})", fontweight="bold")
    axes[0].set_xlabel("Passos de tempo (t)")
    axes[0].set_ylabel("Densidade de árvores (ρ)")
    axes[0].set_ylim(0, 0.7)
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.25)

    conjuntos = [("Sem supressão", base[:n])] + [
        (f"s ≤ {lim}", supressao[lim]) for lim in LIMIARES_SUPRESSAO]
    for (rotulo, rodadas), cor in zip(conjuntos, cores):
        c, p = pdf_log_inteira(np.concatenate([r["eventos"] for r in rodadas]))
        axes[1].loglog(c, p, "o-", color=cor, markersize=4, linewidth=0.8, label=rotulo)
    axes[1].set_title("B. Distribuição de tamanhos por limiar",
                      fontweight="bold")
    axes[1].set_xlabel("Tamanho do incêndio, s (células)")
    axes[1].set_ylabel("Densidade de probabilidade, P(s)")
    axes[1].legend()
    axes[1].grid(True, which="both", ls="-", alpha=0.2)

    limiares = [0] + list(LIMIARES_SUPRESSAO)
    mets = [metricas(base[:n], L)] + [metricas(supressao[lim], L) for lim in LIMIARES_SUPRESSAO]
    x = np.arange(len(limiares))
    axes[2].bar(x, [m["frac_area_grandes"] for m in mets],
                yerr=[m["frac_area_grandes_dp"] for m in mets], color=cores, capsize=3)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["0"] + [str(lim) for lim in LIMIARES_SUPRESSAO])
    axes[2].set_xlabel("Limiar de supressão (células)")
    axes[2].set_ylabel("Fração da área queimada em s ≥ L²/4")
    axes[2].set_title("C. Área queimada em megaincêndios", fontweight="bold")
    axes[2].grid(alpha=0.25, axis="y")

    plt.tight_layout()
    plt.savefig("figura2_supressao.png", dpi=300)
    plt.close(fig)

# ==============================================================================
# 6. EXECUÇÃO
# ==============================================================================
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # acentos corretos no console do Windows
    t0 = time.time()
    print(f"numpy {np.__version__} | matplotlib {matplotlib.__version__}")
    print(f"L={L} p={P_CRESCIMENTO} f={F_RAIO} f/p={F_RAIO / P_CRESCIMENTO:.4f} "
          f"transiente={PASSOS_TRANSIENTE} coleta={PASSOS_COLETA} "
          f"sementes={SEED}..{SEED + N_SEMENTES - 1}\n")

    # --- Caso base -----------------------------------------------------------
    base = experimento_base()
    m = metricas(base, L)
    eventos_base = [r["eventos"] for r in base]
    tau_med, tau_dp, tau_conj = resumo_tau(eventos_base)
    print("== CASO BASE ==")
    print(f"Incêndios por réplica (média): {m['n_eventos']:.0f}")
    print(f"Densidade média estacionária: {m['dens_media']:.3f} "
          f"(dp entre réplicas {m['dens_dp_replicas']:.3f}; "
          f"flutuação temporal média {m['dens_flutuacao']:.3f})")
    print(f"Tamanho máximo médio de incêndio: {m['s_max']:.0f} células "
          f"({m['s_max'] / (L * L):.1%} da grade)")
    print(f"tau (MLE truncado, s em [{S_MIN_AJUSTE}, {S_MAX_AJUSTE}]): "
          f"{tau_med:.3f} ± {tau_dp:.3f} (média ± dp entre réplicas); "
          f"conjunto agregado: {tau_conj:.3f}")
    r0 = base[0]
    print(f"Semente {SEED} isolada: {r0['eventos'].size} incêndios, "
          f"densidade {r0['densidade'][PASSOS_TRANSIENTE:].mean():.3f}, "
          f"tau MLE {tau_mle(r0['eventos'], S_MIN_AJUSTE, S_MAX_AJUSTE)[0]:.3f}")

    print("\nSensibilidade de tau à faixa de ajuste (conjunto agregado):")
    todos = np.concatenate(eventos_base)
    for s_min, s_max in ((1, 1000), (5, 1000), (10, 1000), (10, 3000), (20, 500), (10, 300)):
        t_mle, n = tau_mle(todos, s_min, s_max)
        print(f"  [{s_min:>3}, {s_max:>4}]  MLE = {t_mle:.3f} (n = {n})  "
              f"MQO = {tau_mqo(todos, s_min, s_max):.3f}")

    figura_1(base, m)

    # --- Tamanho finito ------------------------------------------------------
    print("\n== TAMANHO FINITO (mesmos p e f) ==")
    print(f"{'L':>5} {'rho':>7} {'s_max':>8} {'s_max/L^2':>10} {'tau':>14}")
    conjuntos = experimento_tamanho_finito()
    conjuntos.append((L, base[:N_SEMENTES_L]))
    for lado, rodadas in sorted(conjuntos, key=lambda x: x[0]):
        mm = metricas(rodadas, lado)
        tm, td, _ = resumo_tau([r["eventos"] for r in rodadas])
        print(f"{lado:>5} {mm['dens_media']:>7.3f} {mm['s_max']:>8.0f} "
              f"{mm['s_max'] / lado ** 2:>10.3f} {tm:>8.3f} ± {td:.3f}")

    # --- Supressão -----------------------------------------------------------
    sup = experimento_supressao()
    n = N_SEMENTES_SUPRESSAO
    print(f"\n== SUPRESSÃO (incêndios com s <= limiar são apagados; {n} réplicas, "
          f"mesmas sementes; média ± dp) ==")
    print(f"{'limiar':>7} {'rho':>7} {'queimaram':>10} {'suprimidos':>11} "
          f"{'s_max':>7} {'área total':>11} {'N(s>=L²/4)':>14} {'fração da área':>16}")
    for lim, rodadas in [(0, base[:n])] + list(sup.items()):
        mm = metricas(rodadas, L)
        print(f"{lim:>7} {mm['dens_media']:>7.3f} {mm['n_eventos']:>10.0f} "
              f"{mm['n_suprimidos']:>11.0f} {mm['s_max']:>7.0f} {mm['area_total']:>11.0f} "
              f"{mm['n_grandes']:>8.1f} ± {mm['n_grandes_dp']:<4.1f}"
              f"{mm['frac_area_grandes']:>9.3f} ± {mm['frac_area_grandes_dp']:.3f}")
    figura_2(base, sup)
    print(f"\nTempo total: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
