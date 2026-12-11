from pathlib import Path
import argparse
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from filtros import ler_wav, salvar_wav, snr, projetar_separacao

def main():
    p = argparse.ArgumentParser()
    p.add_argument('sinal1', type=Path)
    p.add_argument('sinal2', type=Path)
    p.add_argument('--saida', type=Path, default=Path('.'))
    a = p.parse_args()
    out = a.saida
    (out / 'figuras').mkdir(parents=True, exist_ok=True)
    fs, x = ler_wav(a.sinal1)
    fs2, y = ler_wav(a.sinal2)
    assert fs == fs2 and len(x) == len(y)
    tuba = ler_wav(out / 'tuba.wav')[1]
    flautim = ler_wav(out / 'flautim.wav')[1]
    v = ler_wav(out / 'sinal2_filtrado.wav')[1]
    i = round(0.6 * len(x))
    sos = signal.butter(6, 2200, fs=fs, output='sos')
    b = salvar_wav(out / 'sinal2_butterworth_comparacao.wav', fs, np.concatenate([signal.sosfiltfilt(sos, y[:i]), signal.sosfiltfilt(sos, y[i:])]))
    i = round(0.6 * len(x))
    vals = [(snr(x, z), snr(x[i:], z[i:])) for z in (y, b, v)]
    print(vals)
    with open(out / 'comparacao_medidas.tex', 'w', encoding='utf-8') as f:
        for name, val in zip(('Base', 'Butter', 'Espectral'), vals):
            for suf, num in zip(('Total', 'Teste'), val):
                f.write('\\newcommand{\\m' + name + suf + '}{' + f'{num:.2f}'.replace('.', ',') + '}\n')
        f.write('\\newcommand{\\mVantagem}{' + f'{vals[2][0] - vals[1][0]:.2f}'.replace('.', ',') + '}\n')
    plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8})

    def temporal(name, series):
        fig, axs = plt.subplots(len(series), 1, figsize=(5.2, 1.34 * len(series) + 0.35), sharex=True, sharey=True, layout='constrained')
        axs = np.atleast_1d(axs)
        for ax, (label, z) in zip(axs, series):
            n = 240
            k = int(np.ceil(len(z) / n))
            q = np.pad(z, (0, k * n - len(z)), mode='edge').reshape(k, n)
            t = np.minimum(np.arange(k) * n + (n - 1) / 2, len(z) - 1) / fs
            ax.fill_between(t, q.min(1), q.max(1), color='#235b83', linewidth=0)
            ax.set_title(label, loc='left')
            ax.set_ylim(-1, 1)
            ax.set_ylabel('Amplitude')
            ax.grid(alpha=0.2)
            ax.set_xlim(0, len(z) / fs)
        axs[-1].set_xlabel('Tempo (s)')
        fig.savefig(out / 'figuras' / f'{name}.pdf')
        plt.close(fig)
    temporal('tempo_entradas', [('Sinal 1 — sinal composto original', x), ('Sinal 2 — sinal composto com ruído', y)])
    temporal('tempo_separados', [('Saída passa-baixas — tuba', tuba), ('Saída passa-altas — flautim', flautim)])
    temporal('tempo_ruido', [('Butterworth convencional', b), ('Subtração espectral', v)])
    _, _, _, _, _, filtros = projetar_separacao(fs)
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.8), layout='constrained')
    th = np.linspace(0, 2 * np.pi, 500)
    for ax, (nome, s) in zip(axs, filtros.items()):
        z = np.full(12, -1.0 if nome == 'tuba' else 1.0)
        pol = np.concatenate([np.roots(row[3:]) for row in s])
        ax.plot(np.cos(th), np.sin(th), '--', color='.6', lw=0.8)
        ax.scatter(z.real, z.imag, facecolors='none', edgecolors='#235b83', label='Zeros (12)')
        ax.scatter(pol.real, pol.imag, marker='x', c='#b64b37', label='Polos')
        ax.set(title=nome.capitalize(), xlabel='Re(z)', ylabel='Im(z)', xlim=(-1.15, 1.15), ylim=(-1.15, 1.15), aspect='equal')
        ax.grid(alpha=0.2)
        ax.legend(loc='lower center')
    fig.savefig(out / 'figuras/polos_zeros.pdf')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.2, 2.7), layout='constrained')
    for label, z in [('Original limpo', x), ('Com ruído', y), ('Butterworth', b), ('Subtração espectral', v)]:
        f, d = signal.welch(z, fs, nperseg=8192)
        ax.plot(f, 10 * np.log10(np.maximum(d, 1e-20)), label=label, lw=0.9)
    ax.set(xlim=(0, 10000), xlabel='Frequência (Hz)', ylabel='DSP (dBFS/Hz)')
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    fig.savefig(out / 'figuras/comparacao_ruido.pdf')
    plt.close(fig)
if __name__ == '__main__':
    main()
