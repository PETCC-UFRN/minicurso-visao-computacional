"""Geração das figuras didáticas do Dia 1 (Amostragem, Quantização e Resoluções)."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIA1 = BASE_DIR / "assets" / "dia_1"


def checar_dimensoes(caminho_img: Path) -> tuple[int, int]:
    """Retorna e imprime (largura, altura) de uma imagem."""
    with Image.open(caminho_img) as img:
        largura, altura = img.size
    print(f"{caminho_img.name} -> Largura: {largura}, Altura: {altura}")
    return largura, altura


def plot_amostragem_quantizacao(
    caminho_img: Path,
    linha_relativa: float = 0.40,
    n_samples: int = 24,
    n_levels: int = 8,
    ruido: float = 0.02,
    salvar_como: Path | None = None,
    mostrar: bool = False,
) -> None:
    """Gera o painel 2x2 ilustrando imagem contínua, perfil AB, amostragem e quantização."""
    img = np.asarray(Image.open(caminho_img).convert("L"), dtype=float) / 255.0
    altura, largura = img.shape

    row_idx = int(np.clip(linha_relativa, 0, 0.999) * altura)
    scan_line = img[row_idx, :]

    if ruido > 0:
        rng = np.random.default_rng(42)
        scan_line = np.clip(scan_line + rng.normal(0, ruido, size=scan_line.shape), 0.0, 1.0)

    x_scan = np.linspace(0, 1, largura)

    sample_idx = np.linspace(0, largura - 1, n_samples, dtype=int)
    x_samples = x_scan[sample_idx]
    y_samples = scan_line[sample_idx]

    levels = np.linspace(0.06, 0.94, n_levels)
    y_quantized = levels[np.argmin(np.abs(y_samples[:, None] - levels[None, :]), axis=1)]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=130)
    fig.patch.set_facecolor("white")

    def draw_sampling_axis(ax, x_pts, label=None):
        y_base = -0.08
        ax.plot([0, 1], [y_base, y_base], color="black", lw=1)
        for xp in x_pts:
            ax.plot([xp, xp], [y_base, y_base + 0.04], color="black", lw=0.8)
        if label:
            ax.text(0.5, y_base - 0.06, label, ha="center", va="top", fontsize=11)

    def draw_quant_ticks(ax, x_pos, lvls):
        for lv in lvls:
            ax.plot([x_pos, x_pos + 0.03], [lv, lv], color="black", lw=0.9)

    # Painel (a): Imagem original com linha de varredura AB
    ax_a = axes[0, 0]
    ax_a.imshow(img, cmap="gray", vmin=0, vmax=1)
    ax_a.axhline(row_idx, color="red", lw=1.2)
    ax_a.text(largura * 0.02, row_idx - altura * 0.03, "A", color="red", fontsize=11, style="italic", weight="bold")
    ax_a.text(largura * 0.94, row_idx - altura * 0.03, "B", color="red", fontsize=11, style="italic", weight="bold")
    ax_a.set_title("a", loc="left", fontsize=12)
    ax_a.set_xticks([])
    ax_a.set_yticks([])

    # Painel (b): Perfil de intensidade
    ax_b = axes[0, 1]
    ax_b.plot(x_scan, scan_line, color="#555555", lw=0.9)
    ax_b.text(0.0, 1.03, "A", fontsize=11, style="italic")
    ax_b.text(0.96, 1.03, "B", fontsize=11, style="italic")
    ax_b.text(-0.08, 1.02, "b", fontsize=12, va="top", ha="right")
    ax_b.set_xlim(-0.05, 1.15)
    ax_b.set_ylim(-0.15, 1.12)
    ax_b.axis("off")

    # Painel (c): Amostragem e quantização
    ax_c = axes[1, 0]
    ax_c.plot(x_scan, scan_line, color="#777777", lw=0.8, alpha=0.8)
    ax_c.plot(x_samples, y_samples, "o", mfc="white", mec="black", ms=4, mew=0.9, zorder=3)
    draw_sampling_axis(ax_c, x_samples, label="Amostragem")
    draw_quant_ticks(ax_c, 1.04, levels)

    bar_x, bar_w = 1.10, 0.06
    step_h = (levels[-1] - levels[0]) / max(n_levels - 1, 1)
    for i, lv in enumerate(levels):
        gray_val = i / max(n_levels - 1, 1)
        ax_c.add_patch(
            Rectangle(
                (bar_x, lv - step_h / 2),
                bar_w,
                step_h,
                facecolor=str(gray_val),
                edgecolor="#888888",
                lw=0.5,
            )
        )

    ax_c.text(bar_x + bar_w + 0.04, 0.5, "Quantização", rotation=90, va="center", ha="left", fontsize=11)
    ax_c.text(0.0, 1.03, "A", fontsize=11, style="italic")
    ax_c.text(0.96, 1.03, "B", fontsize=11, style="italic")
    ax_c.text(-0.08, 1.02, "c", fontsize=12, va="top", ha="right")
    ax_c.set_xlim(-0.05, 1.28)
    ax_c.set_ylim(-0.20, 1.12)
    ax_c.axis("off")

    # Painel (d): Linha de varredura digital
    ax_d = axes[1, 1]
    ax_d.plot(x_samples, y_quantized, "s", mfc="white", mec="black", ms=3.8, mew=0.9)
    draw_sampling_axis(ax_d, x_samples)
    draw_quant_ticks(ax_d, 1.04, levels)
    ax_d.text(0.0, 1.03, "A", fontsize=11, style="italic")
    ax_d.text(0.96, 1.03, "B", fontsize=11, style="italic")
    ax_d.text(-0.08, 1.02, "d", fontsize=12, va="top", ha="right")
    ax_d.set_xlim(-0.05, 1.15)
    ax_d.set_ylim(-0.20, 1.12)
    ax_d.axis("off")

    plt.tight_layout()
    if salvar_como:
        plt.savefig(salvar_como, dpi=300, bbox_inches="tight")
    if mostrar:
        plt.show()
    plt.close(fig)


def plot_resolucao_intensidade(
    caminho_img: Path,
    bits_list: tuple[int, ...] = (8, 4, 2),
    salvar_como: Path | None = None,
    mostrar: bool = False,
) -> None:
    """Compara a mesma imagem quantizada em diferentes profundidades de bits (L = 2^k)."""
    img = np.asarray(Image.open(caminho_img).convert("L"), dtype=float)

    fig, axes = plt.subplots(1, len(bits_list), figsize=(4 * len(bits_list), 4), dpi=130)
    fig.patch.set_facecolor("white")

    for ax, k in zip(np.atleast_1d(axes), bits_list):
        L = 2**k
        passo = 256.0 / L
        img_q = np.floor(img / passo) * (255.0 / (L - 1))

        ax.imshow(img_q, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{k} bit{'s' if k > 1 else ''} ($L = {L}$)", fontsize=11)
        ax.axis("off")

    plt.tight_layout()
    if salvar_como:
        plt.savefig(salvar_como, dpi=300, bbox_inches="tight")
    if mostrar:
        plt.show()
    plt.close(fig)


def plot_resolucao_espacial(
    caminho_img: Path,
    larguras: tuple[int, ...] = (1258, 64, 16),
    salvar_como: Path | None = None,
    mostrar: bool = False,
) -> None:
    """Compara a mesma imagem subamostrada em diferentes resoluções espaciais."""
    img_orig = Image.open(caminho_img).convert("L")
    w_orig, h_orig = img_orig.size
    proporcao = h_orig / w_orig

    fig, axes = plt.subplots(1, len(larguras), figsize=(3.5 * len(larguras), 4.5), dpi=130)
    fig.patch.set_facecolor("white")

    for ax, w_nova in zip(np.atleast_1d(axes), larguras):
        h_nova = max(1, int(round(w_nova * proporcao)))
        img_reduzida = img_orig.resize((w_nova, h_nova), Image.Resampling.BILINEAR)

        ax.imshow(np.asarray(img_reduzida), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(f"{w_nova} × {h_nova} pixels", fontsize=11)
        ax.axis("off")

    plt.tight_layout()
    if salvar_como:
        plt.savefig(salvar_como, dpi=300, bbox_inches="tight")
    if mostrar:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    img_base = ASSETS_DIA1 / "gato_estranho.png"

    checar_dimensoes(img_base)

    plot_amostragem_quantizacao(
        img_base,
        linha_relativa=0.40,
        n_samples=24,
        n_levels=8,
        ruido=0.02,
        salvar_como=ASSETS_DIA1 / "amostragem_quantizacao.png",
    )

    plot_resolucao_intensidade(
        img_base,
        bits_list=(8, 4, 2),
        salvar_como=ASSETS_DIA1 / "resolucao_intensidade.png",
    )

    plot_resolucao_espacial(
        img_base,
        larguras=(1258, 64, 16),
        salvar_como=ASSETS_DIA1 / "resolucao_espacial.png",
    )

    print(f"Figuras salvas em: {ASSETS_DIA1}")
