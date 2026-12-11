"""Validação complementar da precisão aritmética e do atraso de grupo."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import signal

from filtros import ler_wav, projetar_separacao


def gravar_csv(caminho, cabecalho, linhas):
    with caminho.open("w", newline="", encoding="utf-8") as arquivo:
        writer = csv.writer(arquivo)
        writer.writerow(cabecalho)
        writer.writerows(linhas)


def atraso_grupo_ms(sos, fs, frequencia, delta=0.1):
    f = np.array([frequencia - delta, frequencia + delta])
    _, h = signal.freqz_sos(sos, worN=f, fs=fs)
    fase = np.unwrap(np.angle(h))
    return -1000 * (fase[1] - fase[0]) / (2 * np.pi * (f[1] - f[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sinal", type=Path, default=Path("audios/originais/Sinal1.wav"))
    parser.add_argument("--saida", type=Path, default=Path("resultados"))
    args = parser.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    fs, x = ler_wav(args.sinal)
    _, _, _, _, _, filtros = projetar_separacao(fs)
    frequencias = {"tuba": (92.87, 330.50), "flautim": (1166.71, 1563.82)}
    erros, atrasos = [], []

    for nome, sos in filtros.items():
        referencia = signal.sosfilt(sos, x)
        simples = signal.sosfilt(sos.astype(np.float32), x.astype(np.float32))
        erro = simples.astype(np.float64) - referencia
        rms = np.sqrt(np.mean(erro**2))
        maximo = np.max(np.abs(erro))
        erros.append([nome, f"{rms:.12e}", f"{maximo:.12e}"])
        print(f"{nome}: RMS={rms:.6e}, máximo={maximo:.6e}")

        for f in frequencias[nome]:
            atraso = atraso_grupo_ms(sos, fs, f)
            atrasos.append([nome, f"{f:.2f}", f"{atraso:.9f}"])
            print(f"  {f:.2f} Hz: {atraso:.6f} ms")

    gravar_csv(args.saida / "validacao_numerica.csv",
               ["filtro", "erro_rms_float32_vs_float64", "erro_absoluto_maximo"],
               erros)
    gravar_csv(args.saida / "atraso_grupo.csv",
               ["filtro", "frequencia_hz", "atraso_grupo_ms"],
               atrasos)


if __name__ == "__main__":
    main()
