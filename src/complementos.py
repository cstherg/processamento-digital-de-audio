"""Gera as figuras complementares do artigo."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import signal
from filtros import projetar_separacao

def gerar(pasta, fs=48000):
    pasta = Path(pasta)
    pasta.mkdir(exist_ok=True, parents=True)
    fc, wc, _, ordem, _, _ = projetar_separacao(fs)
    w = np.geomspace(wc / 10, wc * 10, 1500)
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    for tipo, nome in [('lowpass', 'Passa-baixas'), ('highpass', 'Passa-altas')]:
        z, p, k = signal.butter(ordem, wc, btype=tipo, analog=True, output='zpk')
        _, h = signal.freqs_zpk(z, p, k, w)
        ax.semilogx(w, 20 * np.log10(np.maximum(abs(h), 1e-15)), label=nome)
    ax.axvline(wc, ls=':', color='k')
    ax.set(xlabel='Frequência angular (rad/s)', ylabel='Magnitude (dB)', ylim=(-85, 3))
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(pasta / 'resposta_analogica.pdf')
    plt.close(fig)

    def canvas(w, h, xlim, ylim):
        fig, ax = plt.subplots(figsize=(w, h))
        ax.set(xlim=xlim, ylim=ylim)
        ax.axis('off')
        return (fig, ax)

    def box(ax, x, y, s):
        ax.text(x, y, s, ha='center', va='center', fontsize=10, bbox=dict(boxstyle='round,pad=.35', fc='white', ec='black'))

    def arrow(ax, a, b):
        ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='->', lw=1.1, shrinkA=0, shrinkB=0))
    fig, ax = canvas(6, 1.0, (0, 10), (0, 2))
    ax.text(0.15, 1, '$x[n]$', va='center')
    ax.text(9.2, 1, '$y[n]$', va='center')
    for i in range(6):
        box(ax, 1.3 + i * 1.35, 1, f'$H_{i + 1}(z)$')
    for i in range(5):
        arrow(ax, (1.83 + i * 1.35, 1), (2.12 + i * 1.35, 1))
    arrow(ax, (0.65, 1), (0.83, 1))
    arrow(ax, (8.55, 1), (9.1, 1))
    fig.savefig(pasta / 'cascata.pdf', bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    fig, ax = canvas(5.5, 3.5, (0, 10), (0, 7))
    for y, b in [(6, '$b_0$'), (3.7, '$b_1$'), (1.3, '$b_2$')]:
        box(ax, 2.5, y, b)
        arrow(ax, (1, y), (2.05, y))
        arrow(ax, (2.95, y), (4.65, y))
        ax.plot(1, y, 'ko', ms=3)
    ax.plot([1, 1], [1.3, 6], color='black')
    ax.text(0.05, 6, '$u[n]$', va='center')
    arrow(ax, (0.7, 6), (1, 6))
    for y in [6, 3.7, 1.3]:
        ax.text(5, y, '+', ha='center', va='center', bbox=dict(boxstyle='circle,pad=.25', fc='white', ec='black'))
    arrow(ax, (5.3, 6), (9.4, 6))
    ax.text(9.5, 6, '$v[n]$', va='center')
    ax.plot([8.5, 8.5], [1.3, 6], color='black')
    for y, a in [(3.7, '$-a_1$'), (1.3, '$-a_2$')]:
        box(ax, 7, y, a)
        arrow(ax, (8.5, y), (7.5, y))
        arrow(ax, (6.5, y), (5.35, y))
        ax.plot(8.5, y, 'ko', ms=3)
    ax.plot(8.5, 6, 'ko', ms=3)
    for y0, y1 in [(1.3, 3.7), (3.7, 6)]:
        mid = (y0 + y1) / 2
        box(ax, 5, mid, '$z^{-1}$')
        arrow(ax, (5, y0 + 0.3), (5, mid - 0.35))
        arrow(ax, (5, mid + 0.35), (5, y1 - 0.3))
    fig.savefig(pasta / 'biquad.pdf', bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)
    fig, ax = canvas(5.5, 3.5, (0, 10), (0, 8))
    for x, y, s in [(4, 7.3, 'Sinal 2'), (4, 6, 'STFT / Hann'), (4, 4.6, 'Potência $|Y|^2$'), (8, 4.6, 'Piso > 16 kHz (60% iniciais)'), (4, 3.1, 'Ganho espectral $G$'), (4, 1.7, '$GY$ e STFT inversa'), (4, 0.4, 'Áudio filtrado')]:
        box(ax, x, y, s)
    for a, b in [(7.3, 6), (6, 4.6), (4.6, 3.1), (3.1, 1.7), (1.7, 0.4)]:
        arrow(ax, (4, a - 0.3), (4, b + 0.3))
    arrow(ax, (5.05, 4.6), (6.05, 4.6))
    arrow(ax, (8, 4.3), (8, 3.1))
    arrow(ax, (8, 3.1), (5.45, 3.1))
    fig.savefig(pasta / 'fluxo_ruido.pdf', bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--saida', type=Path, default=Path('resultados_atividade2/figuras'))
    parser.add_argument('--fs', type=int, default=48000)
    args = parser.parse_args()
    gerar(args.saida, args.fs)
