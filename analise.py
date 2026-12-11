"""
Análise Estatística Não Paramétrica: Comparação de Tempo de Execução (Time_ms)
entre Python, Rust e C++ no Computer Language Benchmarks Game (CLBG).

Autores: Otávio Marquez & Nicolas Nogueira
Disciplina: MCEQ 12576 - Métodos de Computação Experimental e Quantitativa (PUC-Campinas)
Base de dados: Energy-Languages (Pereira et al., 2017; 2021)
               https://github.com/greensoftwarelab/Energy-Languages
               DOI: 10.1016/j.scico.2021.102609 (acessado em 03/12/2026)

Uso:
    python analise.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ==============================================================================
# 1. CONFIGURAÇÕES GERAIS E REPRODUTIBILIDADE
# ==============================================================================
SEED = 2026
N_BOOTSTRAP = 10_000
ALPHA = 0.05

COLUNAS_BRUTAS = ["Benchmark", "Package_J", "Core_J", "GPU_J", "DRAM_J", "Time_ms"]
LINGUAGENS = ["Python", "Rust", "C++"]
ARQUIVOS_CSV = {
    "Python": "Python.csv",
    "Rust": "Rust.csv",
    "C++": "C++.csv",
}

CORES = {
    "Python": {"fill": "#9cf6cb", "edge": "#059669", "bar": "#10b981", "text": "#065f46"},
    "Rust":   {"fill": "#fde68a", "edge": "#d97706", "bar": "#f59e0b", "text": "#92400e"},
    "C++":    {"fill": "#bfdbfe", "edge": "#2563eb", "bar": "#3b82f6", "text": "#1e40af"},
}


def fmt_br(valor: float, casas: int = 2, sinal: bool = False) -> str:
    """Formata número no padrão brasileiro (ponto para milhar, vírgula decimal)."""
    formato = f"{{:{'+' if sinal else ''},.{casas}f}}"
    texto = formato.format(valor)
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_sci_br(valor: float, casas: int = 2) -> str:
    """Formata notação científica com vírgula decimal."""
    if valor >= 0.001:
        return fmt_br(valor, casas=4)
    texto = f"{valor:.{casas}e}".replace(".", ",")
    base, exp = texto.split("e")
    return f"{base} × 10^({int(exp)})"


# ==============================================================================
# 2. LOCALIZAÇÃO, EXTRAÇÃO E LIMPEZA DOS DADOS BRUTOS
# ==============================================================================
def localizar_arquivo_csv(nome_arquivo: str) -> Path:
    """Busca o CSV em dados/brutos/, dados/ ou no diretório atual."""
    candidatos = [
        Path("dados") / "brutos" / nome_arquivo,
        Path("dados") / nome_arquivo,
        Path(nome_arquivo),
    ]
    for caminho in candidatos:
        if caminho.exists():
            return caminho
    raise FileNotFoundError(
        f"Arquivo '{nome_arquivo}' não encontrado em: {[str(c) for c in candidatos]}"
    )


def carregar_e_limpar_dados() -> pd.DataFrame:
    """Carrega Python.csv, Rust.csv e C++.csv, valida integridade e exporta base limpa."""
    frames = []
    for linguagem, nome_arquivo in ARQUIVOS_CSV.items():
        caminho = localizar_arquivo_csv(nome_arquivo)
        df = pd.read_csv(caminho, sep=";", header=None, names=COLUNAS_BRUTAS)
        df["Benchmark"] = df["Benchmark"].astype(str).str.strip()
        for col in COLUNAS_BRUTAS[1:]:
            df[col] = pd.to_numeric(df[col].astype(str).str.strip(), errors="raise")
        df["Linguagem"] = linguagem
        frames.append(df)

    df_limpo = pd.concat(frames, ignore_index=True)

    # Verificação de qualidade (sem valores ausentes ou não positivos em Time_ms)
    assert df_limpo.isnull().sum().sum() == 0, "Foram encontrados valores nulos na base."
    assert (df_limpo["Time_ms"] > 0).all(), "Foram encontrados tempos <= 0 ms."

    # Salva base consolidada limpa conforme estrutura recomendada
    dir_limpos = Path("dados") / "limpos"
    dir_limpos.mkdir(parents=True, exist_ok=True)
    df_limpo.to_csv(dir_limpos / "clbg_tempo_execucao_limpo.csv", index=False)

    return df_limpo


# ==============================================================================
# 3. FUNÇÕES ESTATÍSTICAS AUXILIARES
# ==============================================================================
def holm_bonferroni(p_valores: list[float]) -> np.ndarray:
    """Aplica correção sequencial de Holm-Bonferroni para múltiplas comparações."""
    p_arr = np.asarray(p_valores, dtype=float)
    m = len(p_arr)
    ordem = np.argsort(p_arr)
    p_ordenado = p_arr[ordem]
    ajustado = np.maximum.accumulate((m - np.arange(m)) * p_ordenado)
    ajustado = np.clip(ajustado, 0.0, 1.0)
    resultado = np.empty(m, dtype=float)
    resultado[ordem] = ajustado
    return resultado


def cohen_d(x: np.ndarray, y: np.ndarray) -> float:
    """Calcula d de Cohen (desvio-padrão combinado)."""
    nx, ny = len(x), len(y)
    s_pooled = np.sqrt(
        ((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2)
    )
    return float((np.mean(x) - np.mean(y)) / s_pooled)


def anova_welch(grupos: list[np.ndarray]) -> tuple[float, int, float, float]:
    """Calcula ANOVA unidirecional de Welch para variâncias heterogêneas."""
    k = len(grupos)
    ns = np.array([len(g) for g in grupos], dtype=float)
    medias = np.array([np.mean(g) for g in grupos], dtype=float)
    variancias = np.array([np.var(g, ddof=1) for g in grupos], dtype=float)

    w = ns / variancias
    w_soma = np.sum(w)
    media_ponderada = np.sum(w * medias) / w_soma

    numerador = np.sum(w * (medias - media_ponderada) ** 2) / (k - 1)
    termo = np.sum(((1.0 - w / w_soma) ** 2) / (ns - 1.0))
    denominador = 1.0 + (2.0 * (k - 2) / (k**2 - 1)) * termo

    f_stat = float(numerador / denominador)
    gl1 = k - 1
    gl2 = float((k**2 - 1) / (3.0 * termo))
    p_valor = float(1.0 - stats.f.cdf(f_stat, gl1, gl2))
    return f_stat, gl1, gl2, p_valor


def bootstrap_pareado(
    x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOTSTRAP, seed: int = SEED
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Calcula IC 95% via bootstrap (B=10.000) para ΔMediana e r_rb."""
    rng = np.random.default_rng(seed)
    nx, ny = len(x), len(y)
    boot_delta = np.empty(n_boot, dtype=float)
    boot_rrb = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        xb = rng.choice(x, size=nx, replace=True)
        yb = rng.choice(y, size=ny, replace=True)
        boot_delta[b] = np.median(xb) - np.median(yb)
        u_b, _ = stats.mannwhitneyu(xb, yb, alternative="two-sided")
        boot_rrb[b] = 1.0 - (2.0 * u_b) / (nx * ny)

    ic_delta = tuple(np.percentile(boot_delta, [2.5, 97.5]))
    ic_rrb = tuple(np.percentile(boot_rrb, [2.5, 97.5]))
    return ic_delta, ic_rrb


# ==============================================================================
# 4. GERAÇÃO DAS TABELAS DO ARTIGO (TABELAS 1, 2 E 3)
# ==============================================================================
def gerar_tabela_1(df: pd.DataFrame) -> pd.DataFrame:
    """Tabela 1: Estatísticas descritivas e testes globais."""
    grupos = {lang: df.loc[df["Linguagem"] == lang, "Time_ms"].to_numpy() for lang in LINGUAGENS}
    stats_lang = {}

    for lang, vals in grupos.items():
        q1 = np.percentile(vals, 25)
        med = np.median(vals)
        q3 = np.percentile(vals, 75)
        sw_w, sw_p = stats.shapiro(vals)
        stats_lang[lang] = {
            "Mediana (ms)": fmt_br(med, 2),
            "1º Quartil Q1 (ms)": fmt_br(q1, 2),
            "3º Quartil Q3 (ms)": fmt_br(q3, 2),
            "IIQ (Q3 − Q1) (ms)": fmt_br(q3 - q1, 2),
            "Média (ms)": fmt_br(np.mean(vals), 2),
            "Desvio-Padrão (ms)": fmt_br(np.std(vals, ddof=1), 2),
            "Mínimo (ms)": fmt_br(np.min(vals), 2),
            "Máximo (ms)": fmt_br(np.max(vals), 2),
            "Shapiro-Wilk (W)": fmt_br(sw_w, 4),
            "Shapiro-Wilk (p)": fmt_sci_br(sw_p, 2),
        }

    # Testes globais
    h_stat, p_kw = stats.kruskal(grupos["Python"], grupos["Rust"], grupos["C++"])
    n_total = len(df)
    k = 3
    eps2 = h_stat / (n_total - 1)
    eta2_h = (h_stat - k + 1) / (n_total - k)

    piv_bench = df.pivot_table(index="Benchmark", columns="Linguagem", values="Time_ms", aggfunc="median")
    chi2_f, p_friedman = stats.friedmanchisquare(
        piv_bench["Python"], piv_bench["Rust"], piv_bench["C++"]
    )
    w_kendall = chi2_f / (len(piv_bench) * (k - 1))

    f_welch, gl1, gl2, p_welch = anova_welch([grupos["Python"], grupos["Rust"], grupos["C++"]])

    d_rust = cohen_d(grupos["Python"], grupos["Rust"])
    d_cpp = cohen_d(grupos["Python"], grupos["C++"])

    linhas = [
        ("Mediana (ms)", stats_lang["Python"]["Mediana (ms)"], stats_lang["Rust"]["Mediana (ms)"], stats_lang["C++"]["Mediana (ms)"]),
        ("1º Quartil Q1 (ms)", stats_lang["Python"]["1º Quartil Q1 (ms)"], stats_lang["Rust"]["1º Quartil Q1 (ms)"], stats_lang["C++"]["1º Quartil Q1 (ms)"]),
        ("3º Quartil Q3 (ms)", stats_lang["Python"]["3º Quartil Q3 (ms)"], stats_lang["Rust"]["3º Quartil Q3 (ms)"], stats_lang["C++"]["3º Quartil Q3 (ms)"]),
        ("IIQ (Q3 − Q1) (ms)", stats_lang["Python"]["IIQ (Q3 − Q1) (ms)"], stats_lang["Rust"]["IIQ (Q3 − Q1) (ms)"], stats_lang["C++"]["IIQ (Q3 − Q1) (ms)"]),
        ("Média (ms)", stats_lang["Python"]["Média (ms)"], stats_lang["Rust"]["Média (ms)"], stats_lang["C++"]["Média (ms)"]),
        ("Desvio-Padrão (ms)", stats_lang["Python"]["Desvio-Padrão (ms)"], stats_lang["Rust"]["Desvio-Padrão (ms)"], stats_lang["C++"]["Desvio-Padrão (ms)"]),
        ("Mínimo (ms)", stats_lang["Python"]["Mínimo (ms)"], stats_lang["Rust"]["Mínimo (ms)"], stats_lang["C++"]["Mínimo (ms)"]),
        ("Máximo (ms)", stats_lang["Python"]["Máximo (ms)"], stats_lang["Rust"]["Máximo (ms)"], stats_lang["C++"]["Máximo (ms)"]),
        ("Shapiro-Wilk (W)", stats_lang["Python"]["Shapiro-Wilk (W)"], stats_lang["Rust"]["Shapiro-Wilk (W)"], stats_lang["C++"]["Shapiro-Wilk (W)"]),
        ("Shapiro-Wilk (p)", stats_lang["Python"]["Shapiro-Wilk (p)"], stats_lang["Rust"]["Shapiro-Wilk (p)"], stats_lang["C++"]["Shapiro-Wilk (p)"]),
        ("d de Cohen vs. Py", "—", f"{fmt_br(d_rust, 4)} (grande)", f"{fmt_br(d_cpp, 4)} (grande)"),
        ("Kruskal-Wallis (N=400)", f"H = {fmt_br(h_stat, 2)} (p = {fmt_sci_br(p_kw, 2)})", f"ε² = {fmt_br(eps2, 4)}", f"η²_H = {fmt_br(eta2_h, 4)}"),
        ("Friedman (10 bench.)", f"χ²_F = {fmt_br(chi2_f, 2)} (p = {fmt_br(p_friedman, 4)})", f"W = {fmt_br(w_kendall, 4)}", "Concord. alta"),
        ("ANOVA de Welch", f"F({gl1}; {fmt_br(gl2, 2)}) = {fmt_br(f_welch, 2)} (p = {fmt_sci_br(p_welch, 2)})", "—", "—"),
    ]

    tabela1 = pd.DataFrame(
        linhas, columns=["Métrica", "Python (n=100)", "Rust (n=100)", "C++ (n=200)"]
    )
    return tabela1


def gerar_tabela_2(df: pd.DataFrame) -> pd.DataFrame:
    """Tabela 2: Análise pós-hoc pareada com correção de Holm-Bonferroni."""
    grupos = {lang: df.loc[df["Linguagem"] == lang, "Time_ms"].to_numpy() for lang in LINGUAGENS}
    piv_bench = df.pivot_table(index="Benchmark", columns="Linguagem", values="Time_ms", aggfunc="median")

    pares = [
        ("Py vs. C++", "Python", "C++"),
        ("Py vs. Rust", "Python", "Rust"),
        ("Rust vs. C++", "Rust", "C++"),
    ]

    resultados = []
    p_mwu_brutos, p_wilc_brutos, p_welch_brutos = [], [], []

    for rotulo, l1, l2 in pares:
        x, y = grupos[l1], grupos[l2]
        bx, by = piv_bench[l1].to_numpy(), piv_bench[l2].to_numpy()

        u_stat, p_mwu = stats.mannwhitneyu(x, y, alternative="two-sided")
        w_stat, p_wilc = stats.wilcoxon(bx, by, alternative="two-sided")
        t_stat, p_welch = stats.ttest_ind(x, y, equal_var=False)

        p_mwu_brutos.append(p_mwu)
        p_wilc_brutos.append(p_wilc)
        p_welch_brutos.append(p_welch)

        nx, ny = len(x), len(y)
        r_rb = 1.0 - (2.0 * u_stat) / (nx * ny)
        ps = (u_stat / (nx * ny)) * 100.0
        delta_med = np.median(x) - np.median(y)
        razao_med = np.median(x) / np.median(y)
        ic_delta, ic_rrb = bootstrap_pareado(x, y)
        d_val = cohen_d(x, y)

        resultados.append({
            "rotulo": rotulo,
            "vencedor": l2,
            "u_stat": u_stat,
            "p_mwu": p_mwu,
            "w_stat": w_stat,
            "p_wilc": p_wilc,
            "delta_med": delta_med,
            "ic_delta": ic_delta,
            "razao_med": razao_med,
            "r_rb": r_rb,
            "ic_rrb": ic_rrb,
            "ps": ps,
            "d_val": d_val,
            "t_stat": t_stat,
        })

    p_mwu_holm = holm_bonferroni(p_mwu_brutos)
    p_wilc_holm = holm_bonferroni(p_wilc_brutos)
    p_welch_holm = holm_bonferroni(p_welch_brutos)

    for i, r in enumerate(resultados):
        r["p_mwu_holm"] = p_mwu_holm[i]
        r["p_wilc_holm"] = p_wilc_holm[i]
        r["p_welch_holm"] = p_welch_holm[i]

    def rotulo_d(d: float) -> str:
        ad = abs(d)
        if ad >= 1.2:
            cat = "muito gr."
        elif ad >= 0.8:
            cat = "grande"
        elif ad >= 0.5:
            cat = "médio"
        else:
            cat = "peq."
        return f"{fmt_br(d, 4)} ({cat})"

    metricas = [
        ("Mann-Whitney U", [fmt_br(r["u_stat"], 1) for r in resultados]),
        ("p bruto (MWU)", [fmt_sci_br(r["p_mwu"], 2) for r in resultados]),
        ("p corrigido (Holm)", [fmt_sci_br(r["p_mwu_holm"], 2) for r in resultados]),
        ("Wilcoxon W (10 bench.)", [fmt_br(r["w_stat"], 1) for r in resultados]),
        ("p Wilcoxon (Holm)", [fmt_br(r["p_wilc_holm"], 4) for r in resultados]),
        ("ΔMediana (ms)", [fmt_br(r["delta_med"], 2, sinal=True) for r in resultados]),
        ("IC 95% ΔMediana", [f"[{fmt_br(r['ic_delta'][0], 1, sinal=True)}; {fmt_br(r['ic_delta'][1], 1, sinal=True)}]" for r in resultados]),
        ("Razão de Medianas", [f"{fmt_br(r['razao_med'], 2)}×" for r in resultados]),
        ("Corr. Ponto-Bisser. (r_rb)", [fmt_br(r["r_rb"], 4) for r in resultados]),
        ("IC 95% (r_rb)", [f"[{fmt_br(r['ic_rrb'][0], 4, sinal=True)}; {fmt_br(r['ic_rrb'][1], 4, sinal=True)}]" for r in resultados]),
        ("Prob. Superioridade", [f"{fmt_br(r['ps'], 2)}% ({r['vencedor']})" for r in resultados]),
        ("d de Cohen", [rotulo_d(r["d_val"]) for r in resultados]),
        ("t de Welch (p Holm)", [f"t = {fmt_br(r['t_stat'], 2)} ({fmt_sci_br(r['p_welch_holm'], 2)})" for r in resultados]),
    ]

    dados_tab2 = {"Métrica": [m[0] for m in metricas]}
    for idx, r in enumerate(resultados):
        dados_tab2[r["rotulo"]] = [m[1][idx] for m in metricas]

    return pd.DataFrame(dados_tab2)


def gerar_tabela_3(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tabela 3: Mediana do tempo de execução e razões de velocidade por benchmark."""
    piv = df.pivot_table(index="Benchmark", columns="Linguagem", values="Time_ms", aggfunc="median")
    piv = piv[["Python", "Rust", "C++"]].sort_index()
    piv["Py/Rust"] = piv["Python"] / piv["Rust"]
    piv["Py/C++"] = piv["Python"] / piv["C++"]

    tabela3_fmt = pd.DataFrame({
        "Benchmark": piv.index,
        "Py (ms)": [fmt_br(v, 2) for v in piv["Python"]],
        "Rust (ms)": [fmt_br(v, 2) for v in piv["Rust"]],
        "C++ (ms)": [fmt_br(v, 2) for v in piv["C++"]],
        "Py/Rust": [f"{fmt_br(v, 2)}×" for v in piv["Py/Rust"]],
        "Py/C++": [f"{fmt_br(v, 2)}×" for v in piv["Py/C++"]],
    })
    return tabela3_fmt, piv


# ==============================================================================
# 5. GERAÇÃO DAS FIGURAS DO ARTIGO (FIGURAS 1 E 2)
# ==============================================================================
def plotar_figura_1(df: pd.DataFrame, caminho_saida: Path) -> None:
    """Figura 1: Boxplot + strip plot + média em escala logarítmica."""
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#1e293b"
    plt.rcParams["axes.linewidth"] = 0.9

    fig, ax = plt.subplots(figsize=(10.2, 6.2), dpi=300)
    rng = np.random.default_rng(SEED)

    dados_grupos = [df.loc[df["Linguagem"] == lang, "Time_ms"].to_numpy() for lang in LINGUAGENS]
    posicoes = [1, 2, 3]

    bp = ax.boxplot(
        dados_grupos,
        positions=posicoes,
        widths=0.44,
        patch_artist=True,
        showfliers=False,
        whis=1.5,
        zorder=2,
        medianprops={"color": "#0f172a", "linewidth": 2.4},
        whiskerprops={"color": "#334155", "linewidth": 1.4},
        capprops={"color": "#334155", "linewidth": 1.4},
    )

    for patch, lang in zip(bp["boxes"], LINGUAGENS):
        patch.set_facecolor(CORES[lang]["fill"])
        patch.set_edgecolor(CORES[lang]["edge"])
        patch.set_linewidth(1.8)
        patch.set_alpha(0.85)

    for pos, lang, vals in zip(posicoes, LINGUAGENS, dados_grupos):
        jitter = rng.uniform(-0.11, 0.11, size=len(vals))
        ax.scatter(
            np.full_like(vals, pos, dtype=float) + jitter,
            vals,
            color=CORES[lang]["bar"],
            edgecolors=CORES[lang]["edge"],
            linewidths=0.5,
            alpha=0.55,
            s=28,
            zorder=3,
        )
        media = np.mean(vals)
        ax.scatter(
            [pos],
            [media],
            marker="D",
            s=85,
            color="#dc2626",
            edgecolors="#b91c1c",
            linewidths=0.8,
            zorder=5,
        )

    ax.set_yscale("log")
    ax.set_ylim(0.7, 1.15e6)
    ax.set_xticks(posicoes)
    ax.set_xticklabels(
        ["Python\n(n = 100)", "Rust\n(n = 100)", "C++\n(n = 200)"],
        fontsize=11.5,
        color="#0f172a",
    )
    ax.tick_params(axis="y", labelsize=10.5, colors="#0f172a")
    ax.set_ylabel("Tempo de Execução (ms) — Escala Logarítmica", fontsize=11.5, color="#0f172a", labelpad=8)
    ax.set_title(
        "Distribuição do Tempo de Execução (Mediana, IIQ e Média)",
        fontsize=13.5,
        color="#0f172a",
        pad=14,
    )

    ax.yaxis.grid(True, which="major", linestyle="--", linewidth=0.75, color="#cbd5e1", alpha=0.85, zorder=1)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legenda_media = [
        Line2D(
            [0], [0],
            marker="D",
            color="w",
            label="Média",
            markerfacecolor="#dc2626",
            markeredgecolor="#b91c1c",
            markersize=9,
        )
    ]
    ax.legend(handles=legenda_media, loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=11)

    plt.tight_layout()
    fig.savefig(caminho_saida, dpi=300)
    plt.close(fig)


def plotar_figura_2(piv_numerico: pd.DataFrame, caminho_saida: Path) -> None:
    """Figura 2: Barras horizontais agrupadas por benchmark com speedup sobre Python."""
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#1e293b"
    plt.rcParams["axes.linewidth"] = 0.9

    # Ordena do mais lento (topo) para o mais rápido (base) em Python
    df_ord = piv_numerico.sort_values("Python", ascending=True)
    benchmarks = df_ord.index.tolist()
    y = np.arange(len(benchmarks))
    altura = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 6.6), dpi=300)

    ax.barh(
        y + altura, df_ord["Python"], height=altura,
        color=CORES["Python"]["bar"], edgecolor=CORES["Python"]["edge"], linewidth=1.0,
        label="Python (n = 10/bench)", zorder=3
    )
    ax.barh(
        y, df_ord["Rust"], height=altura,
        color=CORES["Rust"]["bar"], edgecolor=CORES["Rust"]["edge"], linewidth=1.0,
        label="Rust (n = 10/bench)", zorder=3
    )
    ax.barh(
        y - altura, df_ord["C++"], height=altura,
        color=CORES["C++"]["bar"], edgecolor=CORES["C++"]["edge"], linewidth=1.0,
        label="C++ (n = 20/bench)", zorder=3
    )

    def fmt_rotulo_ms(val: float) -> str:
        return fmt_br(val, 0) if val >= 10_000 else fmt_br(val, 1)

    for idx, bench in enumerate(benchmarks):
        v_py = df_ord.loc[bench, "Python"]
        v_rs = df_ord.loc[bench, "Rust"]
        v_cpp = df_ord.loc[bench, "C++"]
        sp_rs = df_ord.loc[bench, "Py/Rust"]
        sp_cpp = df_ord.loc[bench, "Py/C++"]

        ax.text(
            v_py * 1.13, y[idx] + altura,
            f"{fmt_rotulo_ms(v_py)} ms",
            va="center", ha="left", fontsize=8.3, color=CORES["Python"]["text"]
        )
        ax.text(
            v_rs * 1.13, y[idx],
            f"{fmt_rotulo_ms(v_rs)} ms ({fmt_br(sp_rs, 2)}×)",
            va="center", ha="left", fontsize=8.3, color=CORES["Rust"]["text"]
        )
        ax.text(
            v_cpp * 1.13, y[idx] - altura,
            f"{fmt_rotulo_ms(v_cpp)} ms ({fmt_br(sp_cpp, 2)}×)",
            va="center", ha="left", fontsize=8.3, color=CORES["C++"]["text"]
        )

    ax.set_xscale("log")
    ax.set_xlim(1e2, 3.8e6)
    ax.set_yticks(y)
    ax.set_yticklabels(benchmarks, fontsize=10.5, color="#0f172a")
    ax.tick_params(axis="x", labelsize=10.5, colors="#0f172a")
    ax.set_xlabel("Mediana do Tempo de Execução (ms) — Escala Logarítmica", fontsize=11.5, color="#0f172a", labelpad=8)
    ax.set_title(
        "Mediana de Tempo por Benchmark do CLBG e Ganho de Velocidade sobre Python",
        fontsize=13.0,
        color="#0f172a",
        pad=14,
    )

    ax.xaxis.grid(True, which="major", linestyle="--", linewidth=0.75, color="#cbd5e1", alpha=0.85, zorder=1)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=10.2)

    plt.tight_layout()
    fig.savefig(caminho_saida, dpi=300)
    plt.close(fig)


# ==============================================================================
# 6. EXECUÇÃO PRINCIPAL
# ==============================================================================
def main() -> None:
    print("=" * 80)
    print("ANÁLISE ESTATÍSTICA - TEMPO DE EXECUÇÃO (PYTHON vs. RUST vs. C++ | CLBG)")
    print("=" * 80)

    df = carregar_e_limpar_dados()
    print(f"\n[OK] Dados carregados e validados: {len(df)} execuções totais "
          f"(Python={sum(df['Linguagem']=='Python')}, "
          f"Rust={sum(df['Linguagem']=='Rust')}, "
          f"C++={sum(df['Linguagem']=='C++')}).")

    dir_resultados = Path("resultados")
    dir_figuras = Path("figuras")
    dir_resultados.mkdir(parents=True, exist_ok=True)
    dir_figuras.mkdir(parents=True, exist_ok=True)

    # Tabela 1
    tabela1 = gerar_tabela_1(df)
    tabela1.to_csv(dir_resultados / "tabela1_descritiva_testes_globais.csv", index=False)
    print("\n--- TABELA 1: Estatísticas Descritivas e Testes Globais ---")
    print(tabela1.to_string(index=False))

    # Tabela 2
    tabela2 = gerar_tabela_2(df)
    tabela2.to_csv(dir_resultados / "tabela2_posthoc_holm_bonferroni.csv", index=False)
    print("\n--- TABELA 2: Análise Pós-Hoc Pareada (Holm-Bonferroni) ---")
    print(tabela2.to_string(index=False))

    # Tabela 3
    tabela3, piv_numerico = gerar_tabela_3(df)
    tabela3.to_csv(dir_resultados / "tabela3_medianas_por_benchmark.csv", index=False)
    print("\n--- TABELA 3: Medianas e Razões de Velocidade por Benchmark ---")
    print(tabela3.to_string(index=False))

    # Figuras 1 e 2
    fig1_path = dir_figuras / "figura1_distribuicao_tempo.png"
    fig2_path = dir_figuras / "figura2_mediana_benchmark.png"
    plotar_figura_1(df, fig1_path)
    plotar_figura_2(piv_numerico, fig2_path)

    print("\n[OK] Arquivos gerados com sucesso:")
    print(f"  - Base limpa : dados/limpos/clbg_tempo_execucao_limpo.csv")
    print(f"  - Tabelas    : {dir_resultados}/tabela1_*.csv, tabela2_*.csv, tabela3_*.csv")
    print(f"  - Figuras    : {fig1_path}, {fig2_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
