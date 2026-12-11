import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.io import wavfile


GRAVE_HZ = 800.0
AGUDO_HZ = 1100.0
REJEICAO_DB = 15.0
JANELAS = (1024, 2048, 4096)
FATORES = (1, 2, 3, 4, 6, 8)
GANHO_MINIMO = 0.025


def ler_wav(caminho):
    """lê a taxa do cabeçalho e converte PCM16 para escala de fundo de unidade."""
    fs, amostras = wavfile.read(caminho)
    if amostras.ndim != 1 or amostras.dtype != np.int16:
        raise ValueError(f"{caminho.name} deve ser mono em WAV PCM de 16 bits.")
    return fs, amostras.astype(np.float64) / 32768


def salvar_wav(caminho, fs, amostras):
    """exporta PCM16 e retorna as amostras na escala usada nas medições."""
    pcm = np.rint(amostras * 32768)
    if not np.isfinite(pcm).all() or pcm.min() < -32768 or pcm.max() > 32767:
        raise ValueError(f"A saída {caminho.name} excedeu a faixa de PCM16.")
    pcm = pcm.astype(np.int16)
    wavfile.write(caminho, fs, pcm)
    return pcm.astype(np.float64) / 32768


def fft_unilateral(x, fs):
    janela = signal.windows.hann(len(x), sym=False)
    amplitude = np.abs(np.fft.rfft(janela * x)) * 2 / janela.sum()
    amplitude[0] *= 0.5
    if len(x) % 2 == 0:
        amplitude[-1] *= 0.5
    return np.fft.rfftfreq(len(x), 1 / fs), amplitude


def maiores_picos(f, amplitude, inicio, fim):
    picos, _ = signal.find_peaks(amplitude, distance=round(12 / f[1]))
    faixa = picos[(f[picos] >= inicio) & (f[picos] < fim)]
    melhores = faixa[np.argsort(amplitude[faixa])[-5:][::-1]]
    return [(f[k], db_amplitude(amplitude[k])) for k in melhores]


def projetar_separacao(fs):
    """dimensiona o protótipo analógico e o converte em duas cascatas IIR."""
    omega_grave, omega_agudo = 2 * fs * np.tan(
        np.pi * np.array([GRAVE_HZ, AGUDO_HZ]) / fs
    )
    omega_c = np.sqrt(omega_grave * omega_agudo)
    fc = fs / np.pi * np.arctan(omega_c / (2 * fs))
    ordem_limite = np.log(10**(REJEICAO_DB / 10) - 1) / np.log(omega_agudo / omega_grave)
    ordem = 2 * int(np.ceil(ordem_limite / 2))

    filtros = {}
    raios = []
    for nome, tipo in (("tuba", "lowpass"), ("flautim", "highpass")):
        analogico = signal.butter(ordem, omega_c, btype=tipo, analog=True, output="zpk")
        digital = signal.bilinear_zpk(*analogico, fs=fs)
        filtros[nome] = signal.zpk2sos(*digital)
        raios.append(np.max(np.abs(digital[1])))
    return fc, omega_c, ordem_limite, ordem, max(raios), filtros


def analisar_stft(y, fs, janela, piso_fixo=None):
    f, _, espectro = signal.stft(y, fs, window="hann", nperseg=janela,
                                 noverlap=3 * janela // 4, boundary="zeros", padded=True)
    potencia = np.abs(espectro)**2
    piso = (np.median(potencia[f > fs / 3]) / np.log(2)
            if piso_fixo is None else piso_fixo)
    return espectro, potencia, piso


def reduzir_ruido(espectro, potencia, piso, fs, janela, fator, tamanho):
    proporcao = 1 - fator * piso / np.maximum(potencia, 1e-20)
    ganho = np.sqrt(np.maximum(GANHO_MINIMO**2, proporcao))
    _, reconstruido = signal.istft(espectro * ganho, fs, window="hann",
                                    nperseg=janela, noverlap=3 * janela // 4)
    return reconstruido[:tamanho]


def snr(referencia, estimativa):
    erro = estimativa - referencia
    return 10 * np.log10(np.dot(referencia, referencia) / np.dot(erro, erro))


def escolher_reducao(x, y, fs, limite):
    """compara as combinações usando a referência apenas no trecho de ajuste."""
    pontuacoes = {}
    for janela in JANELAS:
        analise = analisar_stft(y[:limite], fs, janela)
        for fator in FATORES:
            candidato = reduzir_ruido(*analise, fs, janela, fator, limite)
            pontuacoes[janela, fator] = snr(x[:limite], candidato)
    escolhido = max(pontuacoes, key=pontuacoes.get)
    return escolhido, pontuacoes


def db_amplitude(amplitude):
    return 20 * np.log10(np.maximum(amplitude, 1e-15))


def db_potencia(potencia):
    return 10 * np.log10(np.maximum(potencia, 1e-25))


def guardar_figura(figura, diretorio, nome):
    figura.savefig(diretorio / f"{nome}.pdf", bbox_inches="tight", pad_inches=0.025)
    plt.close(figura)


def envelope_fft(f, amplitude, bordas):
    """máximo por faixa para mostrar os picos da FFT em uma figura compacta."""
    centros = []
    maximos = []
    indices = np.searchsorted(f, bordas)
    for i, (inicio, fim) in enumerate(zip(indices[:-1], indices[1:])):
        if fim > inicio:
            pico = inicio + np.argmax(amplitude[inicio:fim])
            centros.append(f[pico])
            maximos.append(amplitude[pico])
    return centros, db_amplitude(np.asarray(maximos))


def figuras(diretorio, fs, f, amplitudes, fc, filtros, fw, densidades):
    plt.rcParams.update({
        "font.size": 8.2, "axes.labelsize": 8.7, "legend.fontsize": 7.4,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "lines.linewidth": 1.05,
    })
    diretorio.mkdir(parents=True, exist_ok=True)
    grave = "#255c91"
    agudo = "#b54d1b"
    neutro = "#42454c"

    fig, eixos = plt.subplots(2, 1, figsize=(3.62, 3.42), layout="constrained")
    for ax, bordas in zip(eixos, [np.geomspace(20, fs / 2, 1250), np.linspace(40, 2200, 950)]):
        for i, (amp, cor) in enumerate(zip(amplitudes, [grave, agudo]), start=1):
            ax.plot(*envelope_fft(f, amp, bordas), color=cor, label=f"Sinal {i}", alpha=0.90)
        ax.axvspan(GRAVE_HZ, AGUDO_HZ, color="#d6d9df", alpha=0.54, zorder=-1)
        ax.set(xlabel="Frequência (Hz)", ylabel="Amplitude (dBFS)")
        ax.grid(alpha=0.24, linewidth=0.5)
    eixos[0].set(xscale="log", xlim=(20, fs / 2), ylim=(-126, -24))
    eixos[0].legend(loc="lower left")
    eixos[1].set(xlim=(40, 2200), ylim=(-80, -25))
    guardar_figura(fig, diretorio, "fft_entradas")

    fig, ax = plt.subplots(figsize=(3.62, 2.13), layout="constrained")
    eixo = np.linspace(0, min(2500, fs / 2), 2001)
    for nome, cor in [("tuba", grave), ("flautim", agudo)]:
        _, h = signal.freqz_sos(filtros[nome], worN=eixo, fs=fs)
        ax.plot(eixo, db_amplitude(np.abs(h)), color=cor, label=nome.capitalize())
    ax.axvspan(GRAVE_HZ, AGUDO_HZ, color="#d6d9df", alpha=0.54, zorder=-1)
    ax.axvline(fc, linestyle=":", color=neutro, linewidth=0.9)
    ax.set(xlim=(0, eixo[-1]), ylim=(-85, 3.5), xlabel="Frequência (Hz)", ylabel="Ganho (dB)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.24, linewidth=0.5)
    guardar_figura(fig, diretorio, "resposta_filtros")

    fig, ax = plt.subplots(figsize=(3.62, 2.16), layout="constrained")
    for chave, rotulo, cor, estilo in [
        ("tuba", "Tuba", grave, "-"), ("flautim", "Flautim", agudo, "-"),
        ("sinal1", "Sinal composto original", neutro, ":"),
    ]:
        ax.semilogx(fw[1:], db_potencia(densidades[chave][1:]),
                    color=cor, linestyle=estilo, label=rotulo)
    ax.axvspan(GRAVE_HZ, AGUDO_HZ, color="#d6d9df", alpha=0.54, zorder=-1)
    ax.set(xlim=(20, min(8500, fs / 2)), ylim=(-116, -23),
           xlabel="Frequência (Hz)", ylabel="DSP (dBFS/Hz)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.24, linewidth=0.5)
    guardar_figura(fig, diretorio, "bandas_separadas")

    fig, (ax, ax_erro) = plt.subplots(1, 2, figsize=(7.12, 2.15), layout="constrained")
    for chave, rotulo, cor, estilo in [
        ("sinal2", "Sinal 2", agudo, "-"), ("filtrado", "Sinal 2 filtrado", grave, "-"),
        ("sinal1", "Sinal 1", neutro, ":"),
    ]:
        ax.semilogx(fw[1:], db_potencia(densidades[chave][1:]),
                    color=cor, linestyle=estilo, label=rotulo)
    ax.set(xlim=(20, fs / 2), ylim=(-124, -23),
           xlabel="Frequência (Hz)", ylabel="DSP (dBFS/Hz)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.24, linewidth=0.5)
    for chave, rotulo, cor in [
        ("erro_entrada", "Erro na entrada", agudo), ("erro_saida", "Erro na saída", grave),
    ]:
        ax_erro.semilogx(fw[1:], db_potencia(densidades[chave][1:]), color=cor, label=rotulo)
    ax_erro.set(xlim=(20, fs / 2), ylim=(-110, -47),
                xlabel="Frequência (Hz)", ylabel="DSP do erro (dBFS/Hz)")
    ax_erro.legend(loc="lower left")
    ax_erro.grid(alpha=0.24, linewidth=0.5)
    guardar_figura(fig, diretorio, "reducao_ruido")


def pt(valor, casas=2):
    return f"{round(float(valor), casas) + 0.0:.{casas}f}".replace(".", ",")


def linha_tex(valores):
    return " & ".join(valores) + r" \\" + "\n"


def escrever_medidas(destino, valores, tabelas):
    linhas = ["% Gerado por filtros.py a partir dos arquivos WAV.\n"]
    for chave, valor in valores.items():
        linhas.append(r"\newcommand{\m" + chave + "}{" + str(valor) + "}\n")
    for chave, linhas_tabela in tabelas.items():
        linhas.append(r"\newcommand{\m" + chave + "}{%\n" + linhas_tabela + "}\n")
    destino.write_text("".join(linhas), encoding="utf-8")


def analisar(caminho_limpo, caminho_ruidoso, out):
    fs, x = ler_wav(caminho_limpo)
    fs2, y = ler_wav(caminho_ruidoso)
    if fs != fs2 or len(x) != len(y) or fs <= 2 * AGUDO_HZ or len(x) < 16384:
        raise ValueError("Use o par de gravações mono da atividade com a mesma taxa e duração.")
    atraso = signal.correlate(y - y.mean(), x - x.mean(), method="fft").argmax() - len(x) + 1
    if atraso != 0:
        raise ValueError(f"O atraso de {atraso} amostras impede a medição com referência alinhada.")
    out.mkdir(parents=True, exist_ok=True)

    f, a = fft_unilateral(x, fs)
    _, b = fft_unilateral(y, fs)
    fc, omega_c, ordem_limite, ordem, raio, filtros = projetar_separacao(fs)
    sinais = {"sinal1": x, "sinal2": y}
    for nome, sos in filtros.items():
        sinais[nome] = salvar_wav(out / f"{nome}.wav", fs, signal.sosfilt(sos, x))

    limite = round(0.6 * len(x))
    (janela, fator), pontuacoes = escolher_reducao(x, y, fs, limite)
    analise = analisar_stft(y[:limite], fs, janela)
    teste = analisar_stft(y[limite:], fs, janela, piso_fixo=analise[2])
    reduzido = np.concatenate([
        reduzir_ruido(*analise, fs, janela, fator, limite),
        reduzir_ruido(teste[0], teste[1], analise[2], fs, janela, fator, len(y)-limite),
    ])
    sinais["filtrado"] = salvar_wav(out / "sinal2_filtrado.wav", fs, reduzido)

    ganho_ref = np.dot(x, y) / np.dot(x, x)
    sinais["residuo"] = y - ganho_ref * x
    sinais["erro_entrada"] = y - x
    sinais["erro_saida"] = sinais["filtrado"] - x
    densidades = {}
    for nome, vetor in sinais.items():
        fw, densidades[nome] = signal.welch(vetor, fs, nperseg=8192)

    baixo = fw < GRAVE_HZ
    transicao = (fw >= GRAVE_HZ) & (fw < AGUDO_HZ)
    alto = fw >= AGUDO_HZ
    banda_piso = fw > fs / 3
    frequencias_teste = np.array([92.87, 330.50, 659.97, GRAVE_HZ, fc, AGUDO_HZ,
                                 1166.71, 1467.31, 1563.82, 1737.45])
    ganhos = [
        db_amplitude(np.abs(signal.freqz_sos(sos, worN=frequencias_teste, fs=fs)[1]))
        for sos in filtros.values()
    ]
    referencia_psd = densidades["sinal1"]
    soma_psd = referencia_psd.sum()
    snr_antes = snr(x, y)
    snr_depois = snr(x, sinais["filtrado"])
    ganhos_sos = [np.prod(sos[:, 0]) for sos in filtros.values()]

    valores = {
        "Taxa": pt(fs / 1000, 0), "Amostras": f"{len(x):,}".replace(",", "."),
        "Duracao": pt(len(x) / fs, 3), "Resolucao": pt(fs / len(x), 4),
        "GanhoRef": pt(ganho_ref, 4), "Correlacao": pt(np.corrcoef(x, y)[0, 1], 4),
        "PctGrave": pt(100 * referencia_psd[baixo].sum() / soma_psd, 3),
        "PctVale": pt(100 * referencia_psd[transicao].sum() / soma_psd, 3),
        "PctAgudo": pt(100 * referencia_psd[alto].sum() / soma_psd, 3),
        "Rej": pt(REJEICAO_DB, 0), "Corte": pt(fc, 2),
        "Omega": pt(omega_c, 2), "OrdemMin": pt(ordem_limite, 2),
        "Ordem": ordem, "Raio": pt(raio, 6),
        "VazaTuba": pt(10 * np.log10(densidades["tuba"][alto].sum()
                                    / referencia_psd[alto].sum())),
        "VazaFlautim": pt(10 * np.log10(densidades["flautim"][baixo].sum()
                                       / referencia_psd[baixo].sum())),
        "RejAntiga": pt(db_amplitude(np.abs(signal.freqz_sos(
            projetar_anterior(fs), worN=[1166.71], fs=fs)[1]))[0]),
        "CompJanela": f"{janela:,}".replace(",", "."),
        "JanelaMs": pt(janela * 1000 / fs, 2), "Passo": f"{janela // 4:,}".replace(",", "."),
        "Fator": fator, "AjusteSNR": pt(pontuacoes[janela, fator]),
        "SNRin": pt(snr_antes), "SNRout": pt(snr_depois),
        "Melhora": pt(snr_depois - snr_antes),
        "SNRinTrecho": pt(snr(x[limite:], y[limite:])),
        "SNRoutTrecho": pt(snr(x[limite:], sinais["filtrado"][limite:])),
        "AjusteFim": pt(limite / fs, 3),
        "EnergiaErro": pt(100 * (1 - 10**((snr_antes - snr_depois) / 10)), 1),
        "AtenAlta": pt(db_potencia(densidades["filtrado"][banda_piso].sum() /
                                   densidades["sinal2"][banda_piso].sum())),
    }
    for chave, valor in zip(["GanhoPB", "GanhoPA", "Piso"], [*ganhos_sos, analise[2]]):
        mantissa, expoente = f"{valor:.8e}".split("e")
        valores[chave] = pt(float(mantissa), 7) + r"\times 10^{" + str(int(expoente)) + "}"

    picos = []
    for faixa, inicio, fim in (("Grave", 20, 400), ("Aguda", AGUDO_HZ, 2200)):
        for i, ((f1, a1), (f2, a2)) in enumerate(zip(maiores_picos(f, a, inicio, fim),
                                                     maiores_picos(f, b, inicio, fim))):
            picos.append(linha_tex([faixa if i == 0 else "", pt(f1), pt(a1, 1), pt(f2), pt(a2, 1)]))
    tabelas = {
        "Picos": "".join(picos),
        "Ganhos": "".join(linha_tex([pt(freq), pt(pb), pt(pa)])
                           for freq, pb, pa in zip(frequencias_teste, *ganhos)),
        "Coef": "".join(linha_tex([str(i), pt(a1, 11), pt(a2, 11)])
                         for i, (_, _, _, _, a1, a2) in enumerate(filtros["tuba"], start=1)),
        "Ajustes": "".join(linha_tex([str(j)] + [pt(pontuacoes[j, k], 3) for k in FATORES])
                            for j in JANELAS),
        "Ruido": "".join(linha_tex([rotulo, pt(db_potencia(densidades["residuo"][faixa].mean()))])
                         for rotulo, faixa in [("0--800", baixo), ("800--1.100", transicao),
                                              ("1.100--16.000", alto & ~banda_piso),
                                              ("Acima de 16.000", banda_piso)]),
    }
    figuras(out / "figuras", fs, f, [a, b], fc, filtros, fw, densidades)
    escrever_medidas(out / "medidas.tex", valores, tabelas)
    print(f"Fs={fs} Hz | N={len(x)} | atraso={atraso} amostras")
    print(f"Butterworth: ordem {ordem}, corte {fc:.2f} Hz, raio máximo {raio:.6f}")
    print(f"STFT: {janela} amostras, fator {fator}, SNR {snr_antes:.2f} -> {snr_depois:.2f} dB")


def projetar_anterior(fs):
    """recupera a resposta passa-baixas anterior para conferir o primeiro pico agudo."""
    omega = 2 * fs * np.tan(np.pi * 1072.265625 / fs)
    return signal.zpk2sos(*signal.bilinear_zpk(
        *signal.butter(6, omega, analog=True, output="zpk"), fs=fs
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sinal1", type=Path)
    parser.add_argument("sinal2", type=Path)
    parser.add_argument("--saida", type=Path, default=Path("resultados_atividade2"))
    args = parser.parse_args()
    analisar(args.sinal1, args.sinal2, args.saida)


if __name__ == "__main__":
    main()
