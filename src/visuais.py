"""Gera os gráficos do portfólio a partir das gravações e das saídas WAV."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from scipy import signal

from filtros import ler_wav, fft_unilateral, envelope_fft, db_amplitude, db_potencia, projetar_separacao, snr

ROXO = "#7952A3"
AZUL = "#266A82"
CINZA = "#777380"
TINTA = "#29263B"
FUNDO = "#F8F5FB"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originais", type=Path, default=Path("audios/originais"))
    parser.add_argument("--processados", type=Path, default=Path("audios/processados"))
    parser.add_argument("--saida", type=Path, default=Path("assets"))
    args = parser.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)
    fs, x = ler_wav(args.originais / "Sinal1.wav")
    _, y = ler_wav(args.originais / "Sinal2.wav")
    _, tuba = ler_wav(args.processados / "tuba.wav")
    _, flautim = ler_wav(args.processados / "flautim.wav")
    _, v = ler_wav(args.processados / "sinal2_filtrado.wav")
    _, b = ler_wav(args.processados / "sinal2_butterworth_comparacao.wav")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "text.color": TINTA, "axes.labelcolor": TINTA,
        "xtick.color": TINTA, "ytick.color": TINTA,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#C8BDD7", "axes.facecolor": "white",
        "figure.facecolor": FUNDO, "grid.color": "#DCD5E5",
        "legend.frameon": False, "axes.titleweight": "bold",
    })

    def salvar(fig, nome):
        fig.savefig(args.saida / (nome + ".png"), dpi=160, facecolor=FUNDO)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.8, 4.35))
    fig.subplots_adjust(left=.025, right=.975, bottom=.06, top=.80)
    fig.text(.04, .91, "Do sinal de áudio à saída processada", size=18, weight="bold")
    ax.set(xlim=(0, 10), ylim=(0, 4))
    ax.axis("off")

    def caixa(x0, y0, w, h, rotulo, detalhe, cor=ROXO):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.035,rounding_size=.12",
                     facecolor="white", edgecolor="#D4C8E2", linewidth=1.4))
        ax.text(x0+w/2, y0+h*.65, rotulo, ha="center", va="center", fontsize=11, weight="bold", color=cor)
        ax.text(x0+w/2, y0+h*.27, detalhe, ha="center", va="center", fontsize=9.2)

    def seta(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=ROXO, lw=1.7))

    caixa(.15, 2.53, 2, 1.05, "Sinal 1", "Sinal composto original")
    caixa(2.65, 2.53, 2, 1.05, "FFT / Welch", "Análise espectral")
    caixa(5.15, 2.53, 2, 1.05, "Butterworth", "PB / PA · 12ª ordem")
    caixa(7.65, 2.53, 2.2, 1.05, "Tuba / Flautim", "Separação por bandas")
    for l in [2.15, 4.65, 7.15]:
        seta(l, 3.05, l+.5, 3.05)
    caixa(.15, .70, 2, 1.05, "Sinal 2", "Sinal composto com ruído")
    caixa(2.65, .70, 2, 1.05, "STFT", "Janela Hann")
    caixa(5.15, .70, 2, 1.05, "Subtração espectral", "Ganho / STFT inversa")
    caixa(7.65, .70, 2.2, 1.05, "Áudio filtrado", "Ruído atenuado")
    for l in [2.15, 4.65, 7.15]:
        seta(l, 1.22, l+.5, 1.22)
    ax.text(.15, 3.76, "01  SEPARAÇÃO DE INSTRUMENTOS", fontsize=10, color=ROXO, weight="bold")
    ax.text(.15, 1.92, "02  REDUÇÃO DE RUÍDO", fontsize=10, color=ROXO, weight="bold")
    ax.text(9.85, .12, "WAV PCM16 · 48 kHz", ha="right", fontsize=10, color=CINZA)
    salvar(fig, "fluxo_processamento")

    f, a = fft_unilateral(x, fs)
    _, c = fft_unilateral(y, fs)
    fig, ax = plt.subplots(figsize=(10.8, 4.4))
    fig.subplots_adjust(left=.105, right=.965, bottom=.16, top=.79)
    fig.text(.04,.92,"Análise espectral das gravações",size=18,weight="bold")
    fig.text(.04,.85,"FFT unilateral · janela Hann · detalhe até 2,2 kHz",size=10,color=CINZA)
    for amp, cor, texto in [(a, ROXO, "Sinal composto original"),(c, AZUL, "Com ruído")]:
        ax.plot(*envelope_fft(f, amp, np.linspace(40, 2200, 1000)), color=cor, lw=1.05, label=texto, alpha=.9)
    ax.axvspan(800,1100,color="#DCCBEF",alpha=.65,label="Faixa de transição")
    ax.set(xlim=(40,2200),ylim=(-80,-25),xlabel="Frequência (Hz)",ylabel="Amplitude (dBFS)")
    ax.grid(alpha=.55); ax.legend(loc="upper center", ncol=3, fontsize=10)
    salvar(fig,"analise_espectral")

    fc, _, _, _, _, filtros = projetar_separacao(fs)
    fig, axes = plt.subplots(1,2,figsize=(10.8,4.6))
    fig.subplots_adjust(left=.095,right=.97,bottom=.16,top=.75,wspace=.32)
    fig.text(.04,.92,"Separação por bandas",size=18,weight="bold")
    fig.text(.04,.85,"Butterworth de 12ª ordem · corte digital de 938,14 Hz",size=10,color=CINZA)
    ax=axes[0]; eixo=np.linspace(0,2500,2001)
    for nome,cor in [("tuba",ROXO),("flautim",AZUL)]:
        _,h=signal.freqz_sos(filtros[nome],worN=eixo,fs=fs)
        ax.plot(eixo,db_amplitude(np.abs(h)),color=cor,label=nome.capitalize())
    ax.axvspan(800,1100,color="#DCCBEF",alpha=.65); ax.axvline(fc,color=CINZA,ls=":")
    ax.set(title="Resposta dos filtros",xlabel="Frequência (Hz)",ylabel="Ganho (dB)",ylim=(-85,4),xlim=(0,2500))
    ax=axes[1]
    for dados,cor,nome,ls in [(x,CINZA,"Sinal original",":"),(tuba,ROXO,"Tuba","-"),(flautim,AZUL,"Flautim","-")]:
        fw,d=signal.welch(dados,fs,nperseg=8192)
        ax.semilogx(fw[1:],db_potencia(d[1:]),color=cor,label=nome,ls=ls,lw=1.2)
    ax.axvspan(800,1100,color="#DCCBEF",alpha=.65)
    ax.set(title="Espectro das saídas",xlabel="Frequência (Hz)",ylabel="DSP (dBFS/Hz)",xlim=(20,8500),ylim=(-116,-23))
    for ax in axes: ax.grid(alpha=.5); ax.legend(fontsize=9)
    salvar(fig,"separacao_instrumentos")

    fig,axes=plt.subplots(1,2,figsize=(10.8,4.6),gridspec_kw={"width_ratios":[1.1,1]})
    fig.subplots_adjust(left=.095,right=.96,bottom=.18,top=.74,wspace=.34)
    fig.text(.04,.92,"Redução de ruído",size=18,weight="bold")
    fig.text(.04,.85,"Comparação na mesma escala PCM16 · referência: Sinal 1",size=10,color=CINZA)
    ax=axes[0]
    for dados,cor,nome,ls in [(y,CINZA,"Com ruído","-"),(v,ROXO,"Subtração espectral","-"),(x,AZUL,"Original",":")]:
        fw,d=signal.welch(dados,fs,nperseg=8192)
        ax.semilogx(fw[1:],db_potencia(d[1:]),color=cor,label=nome,ls=ls,lw=1.1)
    ax.set(title="Densidade espectral",xlabel="Frequência (Hz)",ylabel="DSP (dBFS/Hz)",xlim=(20,fs/2),ylim=(-124,-23)); ax.grid(alpha=.5); ax.legend(fontsize=9)
    ax=axes[1]
    vals=[snr(x,z) for z in [y,b,v]]
    ax.barh([2,1,0],vals,color=[CINZA,"#B29BCF",ROXO],height=.56)
    ax.set_yticks([2,1,0],["Com ruído","Butterworth","Subtração\nespectral"],fontsize=9)
    for j,val in zip([2,1,0],vals):
        ax.text(val+.32,j,f"{val:.2f}".replace(".",","),va="center",fontsize=10,weight="bold")
    ax.set(title="SNR (dB)",xlabel="SNR (dB) — maior é melhor",xlim=(0,24)); ax.grid(axis="x",alpha=.5); ax.set_axisbelow(True)
    salvar(fig,"reducao_ruido")


if __name__ == "__main__":
    main()
