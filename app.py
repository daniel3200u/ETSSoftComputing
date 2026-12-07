import ast
import heapq
import io
import math
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplconfig"))

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Optimasi Rute Gudang (GA, NN, SA, ACO) - Z=1",
    page_icon="📦",
    layout="wide",
)

DATA_DIR = (
    Path(__file__).resolve().parent
    / "Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company"
)

GITHUB_BASE = (
    "https://raw.githubusercontent.com/daniel3200u/ETSSoftComputing/refs/heads/main/"
    "Order%20Picking%20Dataset%20from%20a%20Warehouse%20of%20a%20Footwear%20Manufacturing%20Company"
)


@dataclass(frozen=True)
class WarehouseContext:
    df_storage: pd.DataFrame
    df_wave: pd.DataFrame
    df_support: pd.DataFrame
    nav: dict
    labels: list
    idx: dict
    xs: dict
    adj: list
    d_matrix: np.ndarray
    aisle_y: list
    nav_at: dict


@dataclass(frozen=True)
class GAParams:
    generasi_maks: int = 150
    ukuran_populasi: int = 50
    laju_mutasi: float = 0.1
    ukuran_turnamen: int = 3


@dataclass(frozen=True)
class SAParams:
    suhu_awal: float = 1000.0
    suhu_akhir: float = 1e-3
    laju_pendinginan: float = 0.98
    iterasi_per_suhu: int = 20


@dataclass(frozen=True)
class ACOParams:
    jumlah_semut: int = 30
    iterasi_maks: int = 100
    alpha: float = 1.0
    beta: float = 2.0
    rho: float = 0.5
    q: float = 100.0


@dataclass(frozen=True)
class RouteResult:
    nama: str
    rute: list
    jarak: float
    riwayat: list | None = None


def parse_point(value):
    if isinstance(value, str):
        value = ast.literal_eval(value)
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f"Invalid support point coordinate: {value!r}")
    return pd.Series(value, index=["X", "Y", "Z"])


def build_graph(labels, nav, idx):
    adj = [[] for _ in range(len(labels))]

    def add_edge(a, b):
        distance = abs(nav[a][0] - nav[b][0]) + abs(nav[a][1] - nav[b][1])
        adj[idx[a]].append((idx[b], distance))
        adj[idx[b]].append((idx[a], distance))

    for group in ("LC", "CC", "RC"):
        group_labels = sorted(
            [label for label in labels if label.startswith(group)],
            key=lambda label: nav[label][1],
        )
        for a, b in zip(group_labels, group_labels[1:]):
            add_edge(a, b)

    by_y = {}
    for label in labels:
        by_y.setdefault(nav[label][1], {})[label[:2]] = label

    for row_nodes in by_y.values():
        if "LC" in row_nodes and "CC" in row_nodes:
            add_edge(row_nodes["LC"], row_nodes["CC"])
        if "CC" in row_nodes and "RC" in row_nodes:
            add_edge(row_nodes["CC"], row_nodes["RC"])

    return adj


def all_pairs_shortest_paths(adj):
    n = len(adj)
    distances = np.full((n, n), np.inf)
    for source in range(n):
        distances[source, source] = 0.0
        pq = [(0.0, source)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > distances[source, u]:
                continue
            for v, weight in adj[u]:
                if d + weight < distances[source, v]:
                    distances[source, v] = d + weight
                    heapq.heappush(pq, (d + weight, v))
    return distances


@st.cache_resource(show_spinner="Memuat data gudang & membangun graf lorong...")
def load_warehouse_context() -> WarehouseContext:
    storage_source = (
        DATA_DIR / "Storage_Location.csv"
        if (DATA_DIR / "Storage_Location.csv").exists()
        else f"{GITHUB_BASE}/Storage_Location.csv"
    )
    wave_source = (
        DATA_DIR / "Picking_Wave.csv"
        if (DATA_DIR / "Picking_Wave.csv").exists()
        else f"{GITHUB_BASE}/Picking_Wave.csv"
    )
    support_source = (
        DATA_DIR / "Support_Points_Navigation.csv"
        if (DATA_DIR / "Support_Points_Navigation.csv").exists()
        else f"{GITHUB_BASE}/Support_Points_Navigation.csv"
    )

    df_storage = pd.read_csv(storage_source)
    df_wave = pd.read_csv(wave_source, sep=";")
    df_support = pd.read_csv(support_source, sep=";")

    df_wave["locations"] = df_wave["locations"].astype(str).str.strip()
    df_storage["originalLocation"] = df_storage["originalLocation"].astype(str).str.strip()

    parsed = df_support["points_specified"].apply(parse_point)
    for col in ("X", "Y", "Z"):
        df_support[col] = pd.to_numeric(parsed[col], errors="coerce")

    df_storage = df_storage[df_storage["z"] == 1].reset_index(drop=True)
    df_storage["rack_block"] = df_storage["originalLocation"].apply(
        lambda loc: "-".join(loc.split("-")[:2])
    )

    valid_mask = df_picking_locations_mask(df_wave, df_storage)
    df_wave = df_wave[valid_mask].reset_index(drop=True)

    nav = {
        str(row["labels"]).strip(): (float(row["X"]), float(row["Y"]))
        for _, row in df_support.iterrows()
    }
    labels = list(nav.keys())
    idx = {label: i for i, label in enumerate(labels)}

    xs = {}
    for label in labels:
        prefix = label.split("-")[0]
        if prefix not in xs:
            xs[prefix] = nav[label][0]

    adj = build_graph(labels, nav, idx)
    d_matrix = all_pairs_shortest_paths(adj)
    aisle_y = sorted({nav[label][1] for label in labels})
    nav_at = {(label[:2], nav[label][1]): label for label in labels}

    return WarehouseContext(
        df_storage=df_storage,
        df_wave=df_wave,
        df_support=df_support,
        nav=nav,
        labels=labels,
        idx=idx,
        xs=xs,
        adj=adj,
        d_matrix=d_matrix,
        aisle_y=aisle_y,
        nav_at=nav_at,
    )


def df_picking_locations_mask(df_wave: pd.DataFrame, df_storage: pd.DataFrame) -> pd.Series:
    return df_wave["locations"].isin(df_storage["originalLocation"])


def access(x: float, y: float, ctx: WarehouseContext):
    ya = min(ctx.aisle_y, key=lambda aisle: abs(aisle - y))
    g1, g2 = ("LC", "CC") if x < ctx.xs["CC"] else ("CC", "RC")
    return ya, 0.0, ctx.nav_at[(g1, ya)], ctx.nav_at[(g2, ya)]


def get_distance_matrix(locs: np.ndarray, depot_loc: np.ndarray, ctx: WarehouseContext) -> np.ndarray:
    all_points = np.vstack([locs[:, :2], depot_loc[:2]])
    n = len(all_points)
    acc = []
    for x, y in all_points:
        ya, off, a, b = access(x, y, ctx)
        acc.append((x, ya, off, ctx.idx[a], ctx.idx[b], ctx.nav[a][0], ctx.nav[b][0]))

    m_dist = np.zeros((n, n))
    for i in range(n):
        xi, yi, oi, ai, bi, axi, bxi = acc[i]
        for j in range(i + 1, n):
            xj, yj, oj, aj, bj, axj, bxj = acc[j]
            if yi == yj and axi == axj:
                d = oi + oj + abs(xi - xj)
            else:
                d = np.inf
                for ei, exi in ((ai, axi), (bi, bxi)):
                    for ej, exj in ((aj, axj), (bj, bxj)):
                        d = min(d, abs(xi - exi) + ctx.d_matrix[ei, ej] + abs(xj - exj))
                d += oi + oj
            m_dist[i, j] = m_dist[j, i] = d
    return m_dist


def hitung_total_jarak(urutan_rute: list, m_dist: np.ndarray, depot_idx: int) -> float:
    if not urutan_rute:
        return 0.0
    jarak_total = float(m_dist[urutan_rute[0], depot_idx])
    for i in range(len(urutan_rute) - 1):
        jarak_total += float(m_dist[urutan_rute[i], urutan_rute[i + 1]])
    jarak_total += float(m_dist[urutan_rute[-1], depot_idx])
    return jarak_total


def inisialisasi_populasi(ukuran_populasi: int, jumlah_gen: int) -> list:
    populasi = []
    for _ in range(ukuran_populasi):
        individu = list(range(jumlah_gen))
        random.shuffle(individu)
        populasi.append(individu)
    return populasi


def seleksi_turnamen(populasi: list, jarak_populasi: list, ukuran_turnamen: int = 3) -> list:
    k = min(ukuran_turnamen, len(populasi))
    terpilih = random.sample(range(len(populasi)), k)
    terbaik_idx = min(terpilih, key=lambda idx: jarak_populasi[idx])
    return populasi[terbaik_idx]


def crossover_order(induk1: list, induk2: list) -> list:
    ukuran = len(induk1)
    if ukuran < 2:
        return induk1.copy()
    titik1, titik2 = sorted(random.sample(range(ukuran), 2))
    anak = [-1] * ukuran
    anak[titik1:titik2] = induk1[titik1:titik2]
    posisi = titik2
    for gen in induk2:
        if gen not in anak:
            if posisi >= ukuran:
                posisi = 0
            anak[posisi] = gen
            posisi += 1
    return anak


def mutasi_swap(individu: list, laju_mutasi: float) -> list:
    hasil = individu.copy()
    if len(hasil) < 2:
        return hasil
    for i in range(len(hasil)):
        if random.random() < laju_mutasi:
            j = random.randint(0, len(hasil) - 1)
            hasil[i], hasil[j] = hasil[j], hasil[i]
    return hasil


def jalankan_ga(jumlah_titik: int, m_dist: np.ndarray, params: GAParams) -> RouteResult:
    populasi = inisialisasi_populasi(params.ukuran_populasi, jumlah_titik)
    jarak_terbaik_global = float("inf")
    rute_terbaik_global = list(range(jumlah_titik))
    riwayat_jarak = []

    for _ in range(params.generasi_maks):
        jarak_populasi = [
            hitung_total_jarak(ind, m_dist, jumlah_titik) for ind in populasi
        ]
        min_jarak = min(jarak_populasi)
        if min_jarak < jarak_terbaik_global:
            jarak_terbaik_global = min_jarak
            rute_terbaik_global = populasi[jarak_populasi.index(min_jarak)].copy()
        riwayat_jarak.append(jarak_terbaik_global)

        populasi_baru = []
        for _ in range(params.ukuran_populasi):
            induk1 = seleksi_turnamen(populasi, jarak_populasi, params.ukuran_turnamen)
            induk2 = seleksi_turnamen(populasi, jarak_populasi, params.ukuran_turnamen)
            anak = crossover_order(induk1, induk2)
            anak = mutasi_swap(anak, params.laju_mutasi)
            populasi_baru.append(anak)
        populasi = populasi_baru

    return RouteResult(
        nama="Genetic Algorithm (GA)",
        rute=rute_terbaik_global,
        jarak=jarak_terbaik_global,
        riwayat=riwayat_jarak,
    )


def jalankan_nn(depot_idx: int, jumlah_lokasi: int, m_dist: np.ndarray) -> RouteResult:
    titik_belum_dikunjungi = list(range(jumlah_lokasi))
    rute_nn = []
    total_jarak_nn = 0.0
    posisi_sekarang_idx = depot_idx

    while titik_belum_dikunjungi:
        jarak_terdekat = float("inf")
        titik_selanjutnya_idx = -1
        indeks_dalam_list = -1

        for i, idx in enumerate(titik_belum_dikunjungi):
            jarak = float(m_dist[posisi_sekarang_idx, idx])
            if jarak < jarak_terdekat:
                jarak_terdekat = jarak
                titik_selanjutnya_idx = idx
                indeks_dalam_list = i

        rute_nn.append(titik_selanjutnya_idx)
        total_jarak_nn += jarak_terdekat
        posisi_sekarang_idx = titik_selanjutnya_idx
        titik_belum_dikunjungi.pop(indeks_dalam_list)

    total_jarak_nn += float(m_dist[posisi_sekarang_idx, depot_idx])
    return RouteResult(
        nama="Nearest Neighbor (NN)",
        rute=rute_nn,
        jarak=total_jarak_nn,
    )


def buat_tetangga_sa(rute: list) -> list:
    tetangga = rute.copy()
    n = len(tetangga)
    if n < 2:
        return tetangga

    i, j = sorted(random.sample(range(n), 2))
    if random.random() < 0.5:
        tetangga[i : j + 1] = reversed(tetangga[i : j + 1])
    else:
        tetangga[i], tetangga[j] = tetangga[j], tetangga[i]
    return tetangga


def jalankan_sa(jumlah_titik: int, m_dist: np.ndarray, params: SAParams) -> RouteResult:
    rute_sekarang = list(range(jumlah_titik))
    random.shuffle(rute_sekarang)
    jarak_sekarang = hitung_total_jarak(rute_sekarang, m_dist, jumlah_titik)

    rute_terbaik = rute_sekarang.copy()
    jarak_terbaik = jarak_sekarang
    riwayat_jarak = []
    suhu = params.suhu_awal

    while suhu > params.suhu_akhir:
        for _ in range(params.iterasi_per_suhu):
            rute_baru = buat_tetangga_sa(rute_sekarang)
            jarak_baru = hitung_total_jarak(rute_baru, m_dist, jumlah_titik)
            delta = jarak_baru - jarak_sekarang

            if delta < 0 or random.random() < math.exp(-delta / suhu):
                rute_sekarang = rute_baru
                jarak_sekarang = jarak_baru

                if jarak_sekarang < jarak_terbaik:
                    rute_terbaik = rute_sekarang.copy()
                    jarak_terbaik = jarak_sekarang

        riwayat_jarak.append(jarak_terbaik)
        suhu *= params.laju_pendinginan

    return RouteResult(
        nama="Simulated Annealing (SA)",
        rute=rute_terbaik,
        jarak=jarak_terbaik,
        riwayat=riwayat_jarak,
    )


def jalankan_aco(jumlah_titik: int, m_dist: np.ndarray, params: ACOParams) -> RouteResult:
    depot_idx = jumlah_titik
    n_total = jumlah_titik + 1

    feromon = np.ones((n_total, n_total), dtype=float)
    visibilitas = np.zeros((n_total, n_total), dtype=float)
    for i in range(n_total):
        for j in range(n_total):
            if i != j:
                visibilitas[i, j] = 1.0 / (m_dist[i, j] + 1e-6)

    rute_terbaik_global = list(range(jumlah_titik))
    jarak_terbaik_global = float("inf")
    riwayat_jarak = []

    for _ in range(params.iterasi_maks):
        rute_semua_semut = []
        jarak_semua_semut = []

        for _ in range(params.jumlah_semut):
            posisi_sekarang = depot_idx
            belum_dikunjungi = list(range(jumlah_titik))
            rute_semut = []

            while belum_dikunjungi:
                bobot = [
                    (feromon[posisi_sekarang, tujuan] ** params.alpha)
                    * (visibilitas[posisi_sekarang, tujuan] ** params.beta)
                    for tujuan in belum_dikunjungi
                ]
                total_bobot = sum(bobot)
                if total_bobot <= 0:
                    titik_berikutnya = random.choice(belum_dikunjungi)
                else:
                    titik_berikutnya = random.choices(
                        belum_dikunjungi, weights=bobot, k=1
                    )[0]

                rute_semut.append(titik_berikutnya)
                belum_dikunjungi.remove(titik_berikutnya)
                posisi_sekarang = titik_berikutnya

            jarak_semut = hitung_total_jarak(rute_semut, m_dist, depot_idx)
            rute_semua_semut.append(rute_semut)
            jarak_semua_semut.append(jarak_semut)

            if jarak_semut < jarak_terbaik_global:
                jarak_terbaik_global = jarak_semut
                rute_terbaik_global = rute_semut.copy()

        feromon *= 1.0 - params.rho

        for rute_semut, jarak_semut in zip(rute_semua_semut, jarak_semua_semut):
            delta_feromon = params.q / (jarak_semut + 1e-6)
            jalur_lengkap = [depot_idx] + rute_semut + [depot_idx]
            for k in range(len(jalur_lengkap) - 1):
                u, v = jalur_lengkap[k], jalur_lengkap[k + 1]
                feromon[u, v] += delta_feromon
                feromon[v, u] += delta_feromon

        riwayat_jarak.append(jarak_terbaik_global)

    return RouteResult(
        nama="Ant Colony Optimization (ACO)",
        rute=rute_terbaik_global,
        jarak=jarak_terbaik_global,
        riwayat=riwayat_jarak,
    )


def get_path(p1: tuple, p2: tuple, ctx: WarehouseContext) -> list:
    x1, y1 = p1
    x2, y2 = p2

    ya1, _, a1, b1 = access(x1, y1, ctx)
    ya2, _, a2, b2 = access(x2, y2, ctx)

    axi, bxi = ctx.nav[a1][0], ctx.nav[b1][0]
    axj, bxj = ctx.nav[a2][0], ctx.nav[b2][0]

    if ya1 == ya2 and axi == axj:
        return [(x1, y1), (x1, ya1), (x2, ya1), (x2, y2)]

    best_d = float("inf")
    best_path = []

    for ei, exi in ((a1, axi), (b1, bxi)):
        for ej, exj in ((a2, axj), (b2, bxj)):
            d = abs(x1 - exi) + ctx.d_matrix[ctx.idx[ei], ctx.idx[ej]] + abs(x2 - exj)
            if d < best_d:
                best_d = d
                dist, prev, pq = {ei: 0.0}, {}, [(0.0, ei)]
                while pq:
                    du, u = heapq.heappop(pq)
                    if u == ej:
                        break
                    if du > dist.get(u, float("inf")):
                        continue
                    for v_idx, weight in ctx.adj[ctx.idx[u]]:
                        v = ctx.labels[v_idx]
                        if du + weight < dist.get(v, float("inf")):
                            dist[v] = du + weight
                            prev[v] = u
                            heapq.heappush(pq, (du + weight, v))
                if ej not in dist:
                    continue
                nodes = [ej]
                while nodes[-1] != ei:
                    nodes.append(prev[nodes[-1]])
                nodes.reverse()

                path = [(x1, y1), (x1, ya1), (exi, ya1)]
                for node in nodes:
                    if ctx.nav[node] not in path:
                        path.append(ctx.nav[node])
                if (exj, ya2) not in path:
                    path.append((exj, ya2))
                path.append((x2, ya2))
                path.append((x2, y2))
                best_path = path
    return best_path


def figure_to_png_bytes(fig: plt.Figure, dpi: int = 100) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def buat_grafik_konvergensi(
    ga_res: RouteResult,
    sa_res: RouteResult,
    aco_res: RouteResult,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    configs = [
        (axes[0], ga_res, "#1f77b4", "Konvergensi Genetic Algorithm (GA)", "Generasi"),
        (axes[1], sa_res, "#2ca02c", "Konvergensi Simulated Annealing (SA)", "Langkah Pendinginan"),
        (axes[2], aco_res, "#ff7f0e", "Konvergensi Ant Colony Optimization (ACO)", "Iterasi"),
    ]

    for ax, result, color, title, xlabel in configs:
        history = result.riwayat or [result.jarak]
        ax.plot(
            np.arange(1, len(history) + 1),
            history,
            color=color,
            lw=2,
            label="Best Distance",
        )
        ax.axhline(
            y=result.jarak,
            color="red",
            linestyle="--",
            label=f"Min: {result.jarak:.2f} m",
        )
        ax.set_title(title, fontsize=13, weight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Total Jarak (meter)")
        ax.grid(True, linestyle="--", alpha=0.7)
        ax.legend()

    fig.tight_layout()
    return fig


def buat_visualisasi_rute(
    result: RouteResult,
    depot: np.ndarray,
    titik_kunjungan: np.ndarray,
    ctx: WarehouseContext,
    label_skenario: str,
) -> plt.Figure:
    koordinat_rute_lengkap = (
        [depot] + [titik_kunjungan[idx] for idx in result.rute] + [depot]
    )
    df_pos_floor = ctx.df_storage
    df_sup_floor = ctx.df_support[ctx.df_support["Z"] == 1.0]

    fig, ax = plt.subplots(figsize=(30, 20))

    block_width = 15
    storage_patches = [
        plt.Rectangle((x - block_width / 2, y - 15), block_width, 30)
        for x, y in zip(df_pos_floor["x"], df_pos_floor["y"])
    ]
    ax.add_collection(
        PatchCollection(
            storage_patches,
            edgecolor="black",
            facecolor="white",
            alpha=0.5,
            linewidth=1,
        )
    )

    if not df_sup_floor.empty:
        support_x = df_sup_floor["X"]
        support_y = df_sup_floor["Y"]
        support_labels = df_sup_floor["labels"]
        ax.scatter(
            support_x,
            support_y,
            color="lightgray",
            s=50,
            label="Support Points",
            zorder=2,
        )
        for sx, sy, label in zip(support_x, support_y, support_labels):
            ax.text(sx + 5, sy, label, fontsize=10, color="gray")

        for y_val in df_sup_floor["Y"].unique():
            points_on_y = df_sup_floor[df_sup_floor["Y"] == y_val].sort_values(by="X")
            if len(points_on_y) > 1:
                ax.plot(
                    points_on_y["X"],
                    points_on_y["Y"],
                    color="lightgray",
                    linestyle="--",
                    linewidth=1,
                    zorder=1,
                )

        for x_val in df_sup_floor["X"].unique():
            points_on_x = df_sup_floor[df_sup_floor["X"] == x_val].sort_values(by="Y")
            if len(points_on_x) > 1:
                ax.plot(
                    points_on_x["X"],
                    points_on_x["Y"],
                    color="lightgray",
                    linestyle="--",
                    linewidth=1,
                    zorder=1,
                )

    ax.scatter(
        depot[0],
        depot[1],
        color="green",
        s=400,
        marker="*",
        zorder=5,
        label="DEPOT",
    )
    ax.text(
        depot[0],
        depot[1] + 20,
        "DEPOT (Start/End)",
        color="green",
        weight="bold",
        fontsize=12,
        ha="center",
        bbox=dict(
            facecolor="white",
            edgecolor="green",
            boxstyle="round,pad=0.2",
            alpha=0.8,
        ),
    )

    for i in range(len(koordinat_rute_lengkap) - 1):
        p1 = koordinat_rute_lengkap[i]
        p2 = koordinat_rute_lengkap[i + 1]
        path = get_path((p1[0], p1[1]), (p2[0], p2[1]), ctx)
        if not path:
            path = [(p1[0], p1[1]), (p2[0], p1[1]), (p2[0], p2[1])]

        xs = [point[0] for point in path]
        ys = [point[1] for point in path]
        ax.plot(xs, ys, color="red", ls="-", lw=2.5, alpha=0.8, zorder=3)

        for k in range(len(path) - 1):
            if path[k] == path[k + 1]:
                continue
            mid_x = (path[k][0] + path[k + 1][0]) / 2
            mid_y = (path[k][1] + path[k + 1][1]) / 2
            dx = path[k + 1][0] - path[k][0]
            dy = path[k + 1][1] - path[k][1]
            length = np.hypot(dx, dy)
            if length > 20:
                dx /= length
                dy /= length
                ax.annotate(
                    "",
                    xy=(mid_x + dx * 5, mid_y + dy * 5),
                    xytext=(mid_x - dx * 5, mid_y - dy * 5),
                    arrowprops=dict(
                        arrowstyle="->, head_width=0.5, head_length=0.7",
                        color="red",
                        lw=2.5,
                        alpha=0.8,
                    ),
                    zorder=4,
                )

    for step_idx, point in enumerate(koordinat_rute_lengkap):
        if 0 < step_idx < len(koordinat_rute_lengkap) - 1:
            ax.text(
                point[0],
                point[1] + 25,
                f"Step {step_idx}",
                color="white",
                fontsize=10,
                weight="bold",
                ha="center",
                bbox=dict(
                    facecolor="red",
                    edgecolor="darkred",
                    boxstyle="round,pad=0.3",
                    alpha=0.9,
                ),
                zorder=5,
            )

    ax.set_xticks([])
    ax.set_yticks([])

    margin = 100
    ax.set_xlim(df_pos_floor["x"].min() - margin, df_pos_floor["x"].max() + margin)
    ax.set_ylim(df_pos_floor["y"].min() - margin, df_pos_floor["y"].max() + margin)

    ax.set_title(
        f"Visualisasi Rute ({result.nama}) via Lorong | {label_skenario} | Z=1\n"
        f"Total Jarak = {result.jarak:.2f} m",
        fontsize=18,
        weight="bold",
    )

    red_line = mlines.Line2D(
        [],
        [],
        color="red",
        marker=">",
        linestyle="-",
        lw=2.5,
        label="Rute Kunjungan (Lorong)",
    )
    depot_marker = mlines.Line2D(
        [],
        [],
        color="green",
        marker="*",
        linestyle="None",
        markersize=15,
        label="Depot / Titik Awal",
    )
    ax.legend(handles=[red_line, depot_marker], loc="upper right", fontsize=12)
    fig.tight_layout()
    return fig


def resolve_selected_racks(selected_codes: list, df_storage: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for code in selected_codes:
        code_clean = str(code).strip().upper()
        exact = df_storage[df_storage["originalLocation"].str.upper() == code_clean]
        if not exact.empty:
            record = exact.iloc[0]
            rows.append(
                {
                    "displayLocation": code_clean,
                    "originalLocation": record["originalLocation"],
                    "x": float(record["x"]),
                    "y": float(record["y"]),
                    "z": float(record["z"]),
                }
            )
            continue

        block_matches = df_storage[df_storage["rack_block"].str.upper() == code_clean]
        if not block_matches.empty:
            middle = block_matches[
                block_matches["originalLocation"].str.endswith("-12")
            ]
            record = middle.iloc[0] if not middle.empty else block_matches.iloc[0]
            rows.append(
                {
                    "displayLocation": f"{code_clean} ({record['originalLocation']})",
                    "originalLocation": record["originalLocation"],
                    "x": float(record["x"]),
                    "y": float(record["y"]),
                    "z": float(record["z"]),
                }
            )
    return pd.DataFrame(rows)


def buat_tabel_perbandingan(results: list[RouteResult], jarak_awal: float) -> pd.DataFrame:
    records = []
    for res in results:
        penghematan = (
            (jarak_awal - res.jarak) / jarak_awal * 100.0 if jarak_awal > 0 else 0.0
        )
        records.append(
            {
                "Algoritma": res.nama,
                "Total Jarak (m)": round(res.jarak, 2),
                "Penghematan (%)": round(penghematan, 2),
            }
        )
    return pd.DataFrame(records)


def format_rute_kunjungan(rute: list, df_rute: pd.DataFrame) -> str:
    lokasi = df_rute.iloc[rute]["originalLocation"].tolist()
    return " -> ".join(["DEPOT"] + lokasi + ["DEPOT"])


def render_sidebar(df_support: pd.DataFrame):
    with st.sidebar:
        st.header("⚙️ Konfigurasi Algoritma")

        df_sup_z1 = df_support[df_support["Z"] == 1.0].reset_index(drop=True)
        default_depot_idx = 26 if len(df_sup_z1) > 26 else 0
        depot_options = [
            f"{row['labels']} ({int(row['X'])}, {int(row['Y'])}, Z={int(row['Z'])})"
            for _, row in df_sup_z1.iterrows()
        ]
        selected_depot = st.selectbox(
            "Titik Awal / Depot (Z = 1):",
            options=depot_options,
            index=default_depot_idx,
        )
        depot_row = df_sup_z1.iloc[depot_options.index(selected_depot)]
        depot = np.array(
            [float(depot_row["X"]), float(depot_row["Y"]), float(depot_row["Z"])]
        )

        with st.expander("🧬 Genetic Algorithm (GA)", expanded=True):
            ga_params = GAParams(
                generasi_maks=st.slider("Generasi Maksimum", 20, 500, 150, step=10),
                ukuran_populasi=st.slider("Ukuran Populasi", 10, 200, 50, step=10),
                laju_mutasi=st.slider("Laju Mutasi", 0.01, 0.50, 0.10, step=0.01),
                ukuran_turnamen=st.slider("Ukuran Turnamen", 2, 10, 3, step=1),
            )

        with st.expander("🔥 Simulated Annealing (SA)", expanded=False):
            sa_params = SAParams(
                suhu_awal=float(st.number_input("Suhu Awal", 10.0, 10000.0, 1000.0, step=100.0)),
                suhu_akhir=float(st.select_slider("Suhu Akhir", options=[1e-4, 1e-3, 1e-2, 1e-1], value=1e-3)),
                laju_pendinginan=st.slider("Laju Pendinginan", 0.85, 0.99, 0.98, step=0.01),
                iterasi_per_suhu=st.slider("Iterasi per Suhu", 5, 100, 20, step=5),
            )

        with st.expander("🐜 Ant Colony Optimization (ACO)", expanded=False):
            aco_params = ACOParams(
                jumlah_semut=st.slider("Jumlah Semut", 5, 100, 30, step=5),
                iterasi_maks=st.slider("Iterasi Maksimum", 20, 300, 100, step=10),
                alpha=st.slider("Alpha (Bobot Feromon)", 0.1, 5.0, 1.0, step=0.1),
                beta=st.slider("Beta (Bobot Visibilitas)", 0.1, 5.0, 2.0, step=0.1),
                rho=st.slider("Rho (Evaporasi)", 0.05, 0.95, 0.50, step=0.05),
                q=float(st.number_input("Konstanta Q", 10.0, 1000.0, 100.0, step=10.0)),
            )

        use_seed = st.checkbox("Gunakan Random Seed Tetap", value=False)
        seed_val = int(st.number_input("Random Seed", value=42, step=1)) if use_seed else None

    return depot, str(depot_row["labels"]), ga_params, sa_params, aco_params, seed_val


def render_rack_selector(df_storage: pd.DataFrame, df_wave: pd.DataFrame):
    st.subheader("1️⃣ Pilih Skenario / Rak Penyimpanan (Lantai Z = 1)")

    mode_input = st.radio(
        "Mode Pemilihan Lokasi:",
        options=[
            "Pilih Rak Manual (Blok Rak mis. H-10, K-13 atau Lokasi Spesifik mis. K-13-11)",
            "Pilih Berdasarkan Picking Wave (Dataset Picking_Wave.csv)",
        ],
        horizontal=True,
    )

    rack_blocks = sorted(df_storage["rack_block"].unique().tolist())
    exact_locations = df_storage["originalLocation"].unique().tolist()
    wave_33168_locs = df_wave[df_wave["waveNumber"] == 33168]["locations"].unique().tolist()

    if mode_input.startswith("Pilih Rak Manual"):
        col_format, col_preset = st.columns([2, 1])
        with col_format:
            tipe_opsi = st.selectbox(
                "Format Daftar Rak:",
                options=[
                    "Gabungan: Kode Blok Rak (mis. H-10, K-13) & Lokasi Spesifik (mis. K-13-11)",
                    "Kode Blok Rak Saja (mis. A-14, H-10, K-13, M-13)",
                    "Kode Lokasi Spesifik Saja (mis. A-14-11, H-10-12, K-13-11)",
                ],
            )
        with col_preset:
            st.write("")
            st.write("")
            if st.button("📌 Muat Rak Wave 33168 (9 Lokasi)", width="stretch"):
                st.session_state["manual_racks"] = wave_33168_locs

        if tipe_opsi.startswith("Kode Blok Rak Saja"):
            available_options = rack_blocks
            default_selection = ["H-10", "K-13", "M-13", "P-09"]
        elif tipe_opsi.startswith("Kode Lokasi Spesifik Saja"):
            available_options = exact_locations
            default_selection = wave_33168_locs
        else:
            available_options = rack_blocks + exact_locations
            default_selection = ["H-10", "K-13", "M-13-11", "P-09-13"]

        if "manual_racks" not in st.session_state:
            st.session_state["manual_racks"] = [
                rack for rack in default_selection if rack in available_options
            ]

        valid_current = [
            rack for rack in st.session_state["manual_racks"] if rack in available_options
        ]
        selected_racks = st.multiselect(
            "Pilih rak sesuai urutan kunjungan awal (Z = 1):",
            options=available_options,
            default=valid_current,
        )
        st.session_state["manual_racks"] = selected_racks
        label_skenario = f"Custom ({len(selected_racks)} Rak)"
    else:
        wave_counts = (
            df_wave.groupby("waveNumber")["locations"]
            .nunique()
            .reset_index()
            .rename(columns={"locations": "jumlah_lokasi"})
        )
        wave_map = dict(zip(wave_counts["waveNumber"], wave_counts["jumlah_lokasi"]))
        wave_list = list(wave_map.keys())
        default_wave_idx = wave_list.index(33168) if 33168 in wave_list else 0

        selected_wave = st.selectbox(
            "Pilih Nomor Picking Wave (Z = 1):",
            options=wave_list,
            index=default_wave_idx,
            format_func=lambda w: f"Wave {w} ({wave_map[w]} lokasi unik)",
        )
        selected_racks = (
            df_wave[df_wave["waveNumber"] == selected_wave]["locations"]
            .unique()
            .tolist()
        )
        label_skenario = f"Wave {selected_wave}"

    return resolve_selected_racks(selected_racks, df_storage), label_skenario


def execute_optimization(
    df_rute: pd.DataFrame,
    depot: np.ndarray,
    depot_label: str,
    label_skenario: str,
    ctx: WarehouseContext,
    ga_params: GAParams,
    sa_params: SAParams,
    aco_params: ACOParams,
    seed_val: int | None,
) -> dict:
    if seed_val is not None:
        random.seed(seed_val)
        np.random.seed(seed_val)

    titik_kunjungan = df_rute[["x", "y", "z"]].values
    jumlah_titik = len(titik_kunjungan)
    m_dist = get_distance_matrix(titik_kunjungan, depot[:2], ctx)

    rute_awal_idx = list(range(jumlah_titik))
    awal_res = RouteResult(
        nama="Rute Awal (Tanpa Optimasi)",
        rute=rute_awal_idx,
        jarak=hitung_total_jarak(rute_awal_idx, m_dist, jumlah_titik),
    )
    nn_res = jalankan_nn(jumlah_titik, jumlah_titik, m_dist)
    ga_res = jalankan_ga(jumlah_titik, m_dist, ga_params)
    sa_res = jalankan_sa(jumlah_titik, m_dist, sa_params)
    aco_res = jalankan_aco(jumlah_titik, m_dist, aco_params)

    ordered_results = [awal_res, nn_res, ga_res, sa_res, aco_res]
    df_perbandingan = buat_tabel_perbandingan(ordered_results, awal_res.jarak)

    convergence_png = figure_to_png_bytes(
        buat_grafik_konvergensi(ga_res, sa_res, aco_res),
        dpi=130,
    )

    route_maps = {
        res.nama: figure_to_png_bytes(
            buat_visualisasi_rute(res, depot, titik_kunjungan, ctx, label_skenario),
            dpi=90,
        )
        for res in ordered_results
    }

    return {
        "results": ordered_results,
        "df_perbandingan": df_perbandingan,
        "convergence_png": convergence_png,
        "route_maps": route_maps,
        "df_rute": df_rute,
        "depot": depot,
        "depot_label": depot_label,
        "label_skenario": label_skenario,
    }


def render_optimization_output(data: dict):
    results: list[RouteResult] = data["results"]
    awal_res = results[0]
    optimized_results = results[1:]
    best_res = min(optimized_results, key=lambda r: r.jarak)

    st.divider()
    st.subheader("2️⃣ Ringkasan Perbandingan Jarak Algoritma")

    cols = st.columns(5)
    for col, res in zip(cols, results):
        if res.nama == awal_res.nama:
            col.metric(res.nama, f"{res.jarak:.2f} m")
        else:
            hemat_m = awal_res.jarak - res.jarak
            hemat_pct = (hemat_m / awal_res.jarak * 100.0) if awal_res.jarak > 0 else 0.0
            col.metric(
                res.nama,
                f"{res.jarak:.2f} m",
                delta=f"-{hemat_m:.2f} m ({hemat_pct:.2f}%)",
            )

    st.info(
        f"🏆 Rute paling efisien dicapai oleh **{best_res.nama}** dengan total jarak "
        f"**{best_res.jarak:.2f} meter** dari Depot **{data['depot_label']}**."
    )
    st.dataframe(data["df_perbandingan"], width="stretch", hide_index=True)

    st.divider()
    st.subheader("3️⃣ Grafik Konvergensi (GA, SA, dan ACO)")
    st.image(data["convergence_png"], width="stretch")

    st.divider()
    st.subheader("4️⃣ Visualisasi Peta Rute Pengambilan Barang via Lorong (Z = 1)")
    tabs = st.tabs([f"{res.nama} ({res.jarak:.2f} m)" for res in results])
    for tab, res in zip(tabs, results):
        with tab:
            st.markdown(f"**Urutan Rute {res.nama}:**")
            st.code(format_rute_kunjungan(res.rute, data["df_rute"]), language="text")
            st.image(data["route_maps"][res.nama], width="stretch")


def main():
    st.title("📦 Optimasi Rute Pengambilan Barang pada Gudang (Z = 1)")
    st.markdown(
        "Perbandingan **Genetic Algorithm (GA)**, **Nearest Neighbor (NN)**, "
        "**Simulated Annealing (SA)**, dan **Ant Colony Optimization (ACO)** "
        "berdasarkan jarak graf lorong gudang lantai **Z = 1**."
    )

    ctx = load_warehouse_context()
    depot, depot_label, ga_params, sa_params, aco_params, seed_val = render_sidebar(
        ctx.df_support
    )
    df_rute, label_skenario = render_rack_selector(ctx.df_storage, ctx.df_wave)

    if df_rute.empty:
        st.warning("⚠️ Silakan pilih minimal 1 rak pada lantai Z = 1.")
        return

    with st.expander(
        f"📋 Daftar & Koordinat {len(df_rute)} Lokasi Terpilih (Urutan Input)",
        expanded=True,
    ):
        df_preview = df_rute.copy()
        df_preview.index = np.arange(1, len(df_preview) + 1)
        df_preview.index.name = "No"
        st.dataframe(
            df_preview[["displayLocation", "originalLocation", "x", "y", "z"]].rename(
                columns={
                    "displayLocation": "Rak Dipilih",
                    "originalLocation": "Kode Storage_Location",
                    "x": "X (m)",
                    "y": "Y (m)",
                    "z": "Z",
                }
            ),
            width="stretch",
        )

    if st.button(
        "🚀 RUN Optimasi Rute (GA, NN, SA, ACO) & Visualisasi",
        type="primary",
        width="stretch",
    ):
        with st.spinner("Menjalankan GA, NN, SA, ACO & merender peta rute lorong..."):
            st.session_state["hasil_optimasi"] = execute_optimization(
                df_rute=df_rute,
                depot=depot,
                depot_label=depot_label,
                label_skenario=label_skenario,
                ctx=ctx,
                ga_params=ga_params,
                sa_params=sa_params,
                aco_params=aco_params,
                seed_val=seed_val,
            )

    if "hasil_optimasi" in st.session_state:
        render_optimization_output(st.session_state["hasil_optimasi"])


if __name__ == "__main__":
    main()
