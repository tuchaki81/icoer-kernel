"""
================================================================================
ICOER–TGU Kernel Experiment (v4)
================================================================================

v4 upgrades (requested):
1) Fix output path errors: auto-create output directory.
2) Add "node coherence map" outputs:
   - Snapshot of ICOER_i across nodes (histogram + sorted curve)
   - Network visualization colored by ICOER_i (if networkx layout available)
3) Make node-removal perturbation robust:
   - Deterministic removed-set (random or hubs) returned explicitly
   - Clean mapping old -> new indices and phase slicing
4) Save a compact JSON report with key metrics + optional full histories.

Core definitions:
- Local ICOER:
    ICOER_i(t) = | mean_{j in N(i)} exp(i*(theta_j - theta_i)) |
- Field density:
    rho_field(t) = mean_i ICOER_i(t)
- TGU kernel-weighted coupling:
    dtheta_i/dt = omega_i + (K0/N) * sum_j A_ij * w_ij * sin(theta_j - theta_i)
    w_ij = ((1 + cos(theta_j - theta_i))/2)^N_EXP   (default, nonnegative)



O código simula a dinâmica de um grande número de osciladores acoplados (modelo inspirado no Kuramoto) em uma rede complexa, com uma modificação importante: o acoplamento entre os osciladores não é fixo, mas depende dinamicamente do quão alinhadas estão suas fases (um "kernel de coerência").Principais etapas que o código executa:Cria uma rede
Gera uma rede (geralmente scale-free tipo Barabási–Albert, mas pode ser random, small-world ou lattice) com N nós.
Inicializa osciladores
Cada nó tem:uma frequência natural (ωᵢ, normalmente com pequena dispersão)
uma fase inicial θᵢ (aleatória)

Evolui o sistema no tempo (dinâmica principal)
Usa uma equação modificada do modelo Kuramoto:dθᵢ/dt = ωᵢ + (K₀ / N) × Σⱼ Aᵢⱼ × wᵢⱼ × sin(θⱼ − θᵢ)onde wᵢⱼ é o kernel de coerência:wᵢⱼ = [(1 + cos(θⱼ − θᵢ)) / 2]¹²Esse kernel faz com que:osciladores muito alinhados se acoplem fortemente
osciladores desalinhados praticamente não se acoplem

Calcula métricas em cada passo  R → parâmetro de ordem global clássico (média das exp(iθ))
ICOERᵢ → coerência local de cada nó (média vetorial complexa dos vizinhos normalizada pelo grau)
ρ_field → média de todos os ICOERᵢ (coerência média do "campo")

Executa três fases principais:Fase 1: sincronização inicial a partir de fases aleatórias
Fase 2: cria dois cenários após sincronização parcial:Memory: mantém as fases da periferia, reseta apenas os hubs
Reset: randomiza todas as fases

Fase 3 (opcional): remove uma fração grande de nós (aleatórios ou hubs) e continua a simulação

Registra e compara
A evolução de R e ρ_field nos dois cenários (Memory vs Reset), procurando se há vantagem de manter informação pré-existente (memória da periferia).
Produz gráficos e salva resultados
Mostra curvas temporais comparando Memory e Reset, tanto para R quanto para ρ_field.

Objetivo principal do experimentoTestar a hipótese de que:A coerência informacional (ou coerência de campo) é uma propriedade emergente e distribuída do sistema como um todo, e não depende apenas do estado individual dos elementos.
Mais especificamente, o código busca responder perguntas do tipo:A informação estrutural pré-existente (a coerência que já existia na periferia antes da perturbação) ajuda o sistema a recuperar um estado mais coerente do que partir do zero (reset total)?
Após perturbações severas (reset de fases ou remoção de nós), a coerência local média (ρ_field) consegue se manter ou se reconstruir de forma robusta?
O kernel de coerência fortemente não-linear (estilo ε⁻¹²) gera um comportamento qualitativamente diferente do modelo Kuramoto clássico, especialmente em termos de coerência local vs. global?

Em termos conceituais mais amplos (segundo a motivação TGU/ICOER):Demonstrar que existe uma "densidade de coerência de campo" (ρ_field) que se comporta de forma parcialmente independente do substrato físico (nós individuais)
Mostrar que memória distribuída (preservação parcial de configuração) pode ter vantagens mensuráveis sobre reinicialização completa
Explorar regimes onde a coerência local permanece alta mesmo quando a coerência global é baixa (regime de clusters coerentes, mas sem sincronia macroscópica)

Resumo em uma fraseO código simula osciladores em rede com acoplamento dependente da coerência (kernel TGU), mede coerência local (ICOER) e de campo (ρ_field), e compara a recuperação após perturbação com e sem memória estrutural pré-existente, com o objetivo de investigar se a coerência é uma propriedade emergente e resiliente do campo informacional distribuído.










Python 3. Dependencies: numpy, networkx, matplotlib.
================================================================================
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import os
import json
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

# =============================================================================
# CONFIG
# =============================================================================

@dataclass
class Config:
    # Network
    N: int = 200
    M: int = 4
    TOPOLOGY: str = "scale_free"  # scale_free, random, small_world, lattice

    # Dynamics
    K0: float = 15.0
    OMEGA_STD: float = 0.001
    DT: float = 0.05

    # Experiment phases
    SYNC_STEPS: int = 3000
    RECOVERY_STEPS: int = 1500
    THRESHOLD_SYNC: float = 0.95
    FRACTION_HUBS: float = 0.20  # hubs to reset for "memory" condition

    # TGU kernel
    N_EXP: int = 12
    USE_NONNEG_KERNEL: bool = True

    # Perturbation: node removal
    ENABLE_REMOVAL: bool = True
    REMOVE_AT: int = 220
    REMOVE_FRAC: float = 0.50
    REMOVE_BY: str = "random"  # random or hubs

    # Metrics
    WINDOW_STABILITY: int = 100
    CROSSOVER_WINDOW: int = 20

    # Output
    OUT_DIR: str = "./outputs"
    SAVE_FIG_MAIN: str = "icoer_tgu_v4_main.png"
    SAVE_FIG_NODEMAP: str = "icoer_tgu_v4_nodemap.png"
    SAVE_JSON: str = "icoer_tgu_v4_report.json"

    # If True, store full histories (can make JSON large)
    STORE_FULL_HISTORIES: bool = True


CFG = Config()

# =============================================================================
# NETWORK HELPERS
# =============================================================================

def create_network(cfg: Config, seed: int = 42) -> nx.Graph:
    if cfg.TOPOLOGY == "scale_free":
        return nx.barabasi_albert_graph(cfg.N, cfg.M, seed=seed)
    if cfg.TOPOLOGY == "random":
        p = (2 * cfg.M) / max(cfg.N - 1, 1)
        return nx.erdos_renyi_graph(cfg.N, p, seed=seed)
    if cfg.TOPOLOGY == "small_world":
        k = max(2 * cfg.M, 4)
        p = 0.3
        return nx.watts_strogatz_graph(cfg.N, k, p, seed=seed)
    if cfg.TOPOLOGY == "lattice":
        side = int(np.sqrt(cfg.N))
        G = nx.grid_2d_graph(side, side)
        mapping = {node: i for i, node in enumerate(G.nodes())}
        return nx.relabel_nodes(G, mapping)
    raise ValueError(f"Unknown topology: {cfg.TOPOLOGY}")

def network_stats(G: nx.Graph) -> Dict:
    degs = np.array([d for _, d in G.degree()])
    return {
        "n_nodes": int(G.number_of_nodes()),
        "n_edges": int(G.number_of_edges()),
        "mean_degree": float(degs.mean()) if len(degs) else 0.0,
        "std_degree": float(degs.std()) if len(degs) else 0.0,
        "max_degree": int(degs.max()) if len(degs) else 0,
        "min_degree": int(degs.min()) if len(degs) else 0,
        "clustering": float(nx.average_clustering(G)) if G.number_of_edges() else 0.0,
        "assortativity": float(nx.degree_assortativity_coefficient(G)) if G.number_of_edges() > 0 else float("nan"),
    }

def identify_hubs(G: nx.Graph, fraction: float) -> Tuple[List[int], List[int]]:
    degrees = dict(G.degree())
    sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
    n_hubs = max(1, int(len(G) * fraction))
    hubs = [n for n, _ in sorted_nodes[:n_hubs]]
    periphery = [n for n in G.nodes() if n not in hubs]
    return hubs, periphery

# =============================================================================
# TGU-KURAMOTO MODEL
# =============================================================================

class TGUKuramoto:
    def __init__(self, A: np.ndarray, omegas: np.ndarray, cfg: Config):
        self.A = A.astype(float)
        self.omegas = omegas.astype(float)
        self.cfg = cfg
        self.N = len(omegas)

        self.deg = self.A.sum(axis=1)
        self.deg[self.deg == 0] = 1.0

    @staticmethod
    def global_order(phases: np.ndarray) -> float:
        return float(np.abs(np.mean(np.exp(1j * phases))))

    def _kernel_weights(self, phase_diff: np.ndarray) -> np.ndarray:
        c = np.cos(phase_diff)
        if self.cfg.USE_NONNEG_KERNEL:
            return ((1.0 + c) * 0.5) ** self.cfg.N_EXP
        return (c ** self.cfg.N_EXP)

    def step(self, phases: np.ndarray) -> np.ndarray:
        # phase_diff[i,j] = theta_j - theta_i
        phase_diff = phases[None, :] - phases[:, None]
        W = self._kernel_weights(phase_diff)
        interaction = np.sum(self.A * W * np.sin(phase_diff), axis=1)

        # IMPORTANT: normalize by CURRENT N (after removal)
        dtheta = self.omegas + (self.cfg.K0 / self.N) * interaction
        return phases + dtheta * self.cfg.DT

    def icoer_local(self, phases: np.ndarray) -> np.ndarray:
        phase_diff = phases[None, :] - phases[:, None]
        Z = self.A * np.exp(1j * phase_diff)
        local_complex = np.sum(Z, axis=1) / self.deg
        return np.abs(local_complex).astype(float)

    def rho_field(self, phases: np.ndarray) -> float:
        return float(np.mean(self.icoer_local(phases)))

# =============================================================================
# REMOVAL (ROBUST)
# =============================================================================

def choose_nodes_to_remove(G: nx.Graph, cfg: Config, seed: int) -> List[int]:
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    n_remove = int(len(nodes) * cfg.REMOVE_FRAC)

    if n_remove <= 0:
        return []

    if cfg.REMOVE_BY == "hubs":
        hubs, _ = identify_hubs(G, cfg.REMOVE_FRAC)
        return hubs[:n_remove]

    return rng.choice(nodes, size=n_remove, replace=False).tolist()

def apply_node_removal(G: nx.Graph, remove_nodes: List[int]) -> Tuple[nx.Graph, List[int], Dict[int, int]]:
    """
    Returns:
      - G_new: graph with nodes removed, relabeled 0..n-1
      - keep_old: list of old node ids kept, in the order used for slicing phases
      - old_to_new: mapping from old node id -> new node id
    """
    nodes_old = list(G.nodes())
    remove_set = set(remove_nodes)
    keep_old = [n for n in nodes_old if n not in remove_set]

    G2 = G.copy()
    G2.remove_nodes_from(remove_nodes)

    # relabel to compact indices in keep order
    old_to_new = {old: i for i, old in enumerate(keep_old)}
    G2 = nx.relabel_nodes(G2, old_to_new)

    return G2, keep_old, old_to_new

# =============================================================================
# ANALYSIS HELPERS
# =============================================================================

def detect_crossover(mem: np.ndarray, res: np.ndarray, window: int) -> Optional[int]:
    diff = mem - res
    if len(diff) < 2 * window:
        return None
    smooth = np.convolve(diff, np.ones(window) / window, mode="valid")
    for i in range(len(smooth) - window):
        if np.all(smooth[i:i + window] < 0):
            return int(i)
    return None

def stability_tail(x: np.ndarray, window: int) -> float:
    w = min(window, len(x))
    return float(np.std(x[-w:])) if w > 0 else 0.0

# =============================================================================
# RUN
# =============================================================================

def run_single(cfg: Config, seed: int = 42, verbose: bool = True) -> Dict:
    rng = np.random.default_rng(seed)

    G = create_network(cfg, seed=seed)
    stats0 = network_stats(G)

    # Sync stage
    omegas = rng.normal(0.0, cfg.OMEGA_STD, cfg.N)
    A = nx.to_numpy_array(G)
    model = TGUKuramoto(A, omegas, cfg)

    phases = rng.uniform(0, 2*np.pi, cfg.N)
    sync_R = []
    sync_rho = []

    for t in range(cfg.SYNC_STEPS):
        phases = model.step(phases)
        if t % 100 == 0:
            sync_R.append(model.global_order(phases))
            sync_rho.append(model.rho_field(phases))

    R_sync = model.global_order(phases)
    rho_sync = model.rho_field(phases)

    if verbose:
        print("=== ICOER–TGU v4 ===")
        print("Network:", stats0)
        print(f"Initial synchronized state: R={R_sync:.4f}  rho_field={rho_sync:.4f}")

    # Memory vs Reset setup (based on initial G)
    hubs, periphery = identify_hubs(G, cfg.FRACTION_HUBS)

    phases_mem = phases.copy()
    phases_mem[hubs] = rng.uniform(0, 2*np.pi, len(hubs))  # reset hubs only

    phases_res = rng.uniform(0, 2*np.pi, cfg.N)

    # Recovery histories
    R_mem, R_res = [], []
    rho_mem, rho_res = [], []
    # Node snapshots (ICOER_i)
    snap_before = None
    snap_after = None

    # Potential removal
    removed_nodes = []
    keep_old = list(G.nodes())
    old_to_new = {n: n for n in keep_old}

    G_current = G
    model_current = model
    phases_mem_current = phases_mem.copy()
    phases_res_current = phases_res.copy()

    for t in range(cfg.RECOVERY_STEPS):
        if cfg.ENABLE_REMOVAL and t == cfg.REMOVE_AT:
            # snapshot BEFORE removal
            snap_before = model_current.icoer_local(phases_mem_current)

            removed_nodes = choose_nodes_to_remove(G_current, cfg, seed=seed+999)
            G_new, keep_old, old_to_new = apply_node_removal(G_current, removed_nodes)

            # slice phases by keep_old order (which matches original order list(G_current.nodes()))
            # because keep_old is built in that order.
            # phases arrays are indexed by node id (0..n-1) before relabel, since initial graph uses 0..N-1
            phases_mem_current = phases_mem_current[keep_old]
            phases_res_current = phases_res_current[keep_old]

            # rebuild model
            A_new = nx.to_numpy_array(G_new)
            omegas_new = rng.normal(0.0, cfg.OMEGA_STD, len(G_new))
            model_current = TGUKuramoto(A_new, omegas_new, cfg)
            G_current = G_new

            if verbose:
                print(f"Removal event at t={t}: removed={len(removed_nodes)} new_n={G_current.number_of_nodes()} new_edges={G_current.number_of_edges()}")

        phases_mem_current = model_current.step(phases_mem_current)
        phases_res_current = model_current.step(phases_res_current)

        R_mem.append(model_current.global_order(phases_mem_current))
        R_res.append(model_current.global_order(phases_res_current))

        rho_mem.append(model_current.rho_field(phases_mem_current))
        rho_res.append(model_current.rho_field(phases_res_current))

    # snapshot AFTER recovery (memory)
    snap_after = model_current.icoer_local(phases_mem_current)

    rho_mem_arr = np.array(rho_mem, dtype=float)
    rho_res_arr = np.array(rho_res, dtype=float)

    crossover = detect_crossover(rho_mem_arr, rho_res_arr, cfg.CROSSOVER_WINDOW)

    result = {
        "config": cfg.__dict__,
        "network_stats": stats0,
        "initial_sync": {"R": float(R_sync), "rho_field": float(rho_sync)},
        "recovery": {
            "crossover_time": crossover,
            "stability_tail_memory": stability_tail(rho_mem_arr, cfg.WINDOW_STABILITY),
            "stability_tail_reset": stability_tail(rho_res_arr, cfg.WINDOW_STABILITY),
            "final": {
                "R_memory": float(R_mem[-1]) if R_mem else None,
                "R_reset": float(R_res[-1]) if R_res else None,
                "rho_memory": float(rho_mem_arr[-1]) if len(rho_mem_arr) else None,
                "rho_reset": float(rho_res_arr[-1]) if len(rho_res_arr) else None,
            },
        },
        "removal": {
            "enabled": bool(cfg.ENABLE_REMOVAL),
            "remove_at": int(cfg.REMOVE_AT),
            "remove_frac": float(cfg.REMOVE_FRAC),
            "remove_by": str(cfg.REMOVE_BY),
            "removed_count": int(len(removed_nodes)),
            "removed_nodes": removed_nodes[:50],  # preview only
            "post_removal_n": int(G_current.number_of_nodes()),
            "post_removal_edges": int(G_current.number_of_edges()),
        },
        "node_snapshots": {
            "icoer_before_removal_memory": snap_before.tolist() if snap_before is not None else None,
            "icoer_after_recovery_memory": snap_after.tolist() if snap_after is not None else None,
        },
    }

    if cfg.STORE_FULL_HISTORIES:
        result["histories"] = {
            "sync_R": list(map(float, sync_R)),
            "sync_rho_field": list(map(float, sync_rho)),
            "R_memory": list(map(float, R_mem)),
            "R_reset": list(map(float, R_res)),
            "rho_memory": list(map(float, rho_mem_arr)),
            "rho_reset": list(map(float, rho_res_arr)),
        }

    # store a copy of the final graph for plotting convenience (edge list)
    result["_final_graph_edges"] = list(map(lambda e: (int(e[0]), int(e[1])), G_current.edges()))
    result["_final_graph_n"] = int(G_current.number_of_nodes())

    return result

# =============================================================================
# PLOTTING
# =============================================================================

def ensure_out_dir(cfg: Config) -> str:
    out_dir = cfg.OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def plot_main(res: Dict, cfg: Config, save_path: str):
    Rm = np.array(res["histories"]["R_memory"], dtype=float)
    Rr = np.array(res["histories"]["R_reset"], dtype=float)
    rhom = np.array(res["histories"]["rho_memory"], dtype=float)
    rhor = np.array(res["histories"]["rho_reset"], dtype=float)

    t = np.arange(len(Rm))

    fig = plt.figure(figsize=(14, 10))

    ax1 = plt.subplot(2, 1, 1)
    ax1.plot(t, Rm, label="R (Memory)")
    ax1.plot(t, Rr, label="R (Reset)", linestyle="--")
    if res["removal"]["enabled"]:
        ax1.axvline(res["removal"]["remove_at"], linestyle=":", linewidth=2)
    ax1.set_title("Global Order Parameter R")
    ax1.set_xlabel("Recovery steps")
    ax1.set_ylabel("R")
    ax1.set_ylim(0, 1.05)
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2 = plt.subplot(2, 1, 2)
    ax2.plot(t, rhom, label="rho_field = mean(ICOER_i) (Memory)")
    ax2.plot(t, rhor, label="rho_field = mean(ICOER_i) (Reset)", linestyle="--")
    if res["removal"]["enabled"]:
        ax2.axvline(res["removal"]["remove_at"], linestyle=":", linewidth=2)

    ct = res["recovery"]["crossover_time"]
    if ct is not None:
        ax2.axvline(ct, linestyle="-.", linewidth=2)
        ax2.text(ct, 0.95, f"crossover ~ {ct}", va="top")

    ax2.set_title("Field Coherence Density rho_field (ICOER/TGU)")
    ax2.set_xlabel("Recovery steps")
    ax2.set_ylabel("rho_field")
    ax2.set_ylim(0, 1.05)
    ax2.grid(alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close()

def plot_nodemap(res: Dict, cfg: Config, save_path: str):
    before = res["node_snapshots"]["icoer_before_removal_memory"]
    after = res["node_snapshots"]["icoer_after_recovery_memory"]

    # If removal disabled, before may be None
    if before is None and after is None:
        return

    fig = plt.figure(figsize=(14, 10))

    # Panel 1: ICOER_i distributions (hist)
    ax1 = plt.subplot(2, 2, 1)
    if before is not None:
        ax1.hist(before, bins=20, alpha=0.6, label="before removal (memory)")
    if after is not None:
        ax1.hist(after, bins=20, alpha=0.6, label="after recovery (memory)")
    ax1.set_title("Node-level ICOER_i distribution")
    ax1.set_xlabel("ICOER_i")
    ax1.set_ylabel("count")
    ax1.grid(alpha=0.3)
    ax1.legend()

    # Panel 2: sorted ICOER curve
    ax2 = plt.subplot(2, 2, 2)
    if before is not None:
        ax2.plot(np.sort(before), label="before removal (sorted)")
    if after is not None:
        ax2.plot(np.sort(after), label="after recovery (sorted)")
    ax2.set_title("Sorted ICOER_i (memory)")
    ax2.set_xlabel("node rank")
    ax2.set_ylabel("ICOER_i")
    ax2.grid(alpha=0.3)
    ax2.legend()

    # Panel 3: final network colored by ICOER_i (after)
    ax3 = plt.subplot(2, 1, 2)
    n = res["_final_graph_n"]
    edges = res["_final_graph_edges"]
    Gf = nx.Graph()
    Gf.add_nodes_from(range(n))
    Gf.add_edges_from(edges)

    if after is None:
        after_vals = np.zeros(n)
    else:
        after_vals = np.array(after, dtype=float)

    # layout (fast)
    try:
        pos = nx.spring_layout(Gf, seed=42, k=0.6, iterations=50)
    except Exception:
        pos = None

    if pos is not None:
        nodes = nx.draw_networkx_nodes(
            Gf, pos,
            node_color=after_vals,
            node_size=40,
            cmap="viridis",
            ax=ax3
        )
        nx.draw_networkx_edges(Gf, pos, alpha=0.15, width=0.6, ax=ax3)
        plt.colorbar(nodes, ax=ax3, fraction=0.02, pad=0.02, label="ICOER_i (after recovery)")
        ax3.set_title("Final network colored by ICOER_i (memory)")
        ax3.axis("off")
    else:
        ax3.text(0.5, 0.5, "Layout failed; network plot unavailable", ha="center", va="center")
        ax3.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close()

# =============================================================================
# SAVE
# =============================================================================

def save_json(res: Dict, path: str):
    # remove bulky private keys if desired; keep as-is
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

# =============================================================================
# MAIN
# =============================================================================

def main():
    out_dir = ensure_out_dir(CFG)

    res = run_single(CFG, seed=42, verbose=True)

    if CFG.STORE_FULL_HISTORIES:
        plot_main(res, CFG, os.path.join(out_dir, CFG.SAVE_FIG_MAIN))

    plot_nodemap(res, CFG, os.path.join(out_dir, CFG.SAVE_FIG_NODEMAP))
    save_json(res, os.path.join(out_dir, CFG.SAVE_JSON))

    print("Saved outputs to:", os.path.abspath(out_dir))
    print(" -", CFG.SAVE_FIG_MAIN if CFG.STORE_FULL_HISTORIES else "(main plot skipped)")
    print(" -", CFG.SAVE_FIG_NODEMAP)
    print(" -", CFG.SAVE_JSON)

if __name__ == "__main__":
    main()
