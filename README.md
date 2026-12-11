<h1 align="center">Processamento Digital de Áudio</h1>

<p align="center"><b>Separação de Instrumentos · Análise Espectral · Redução de Ruído</b></p>
<p align="center">Projeto acadêmico de Processamento Digital de Sinais — UFERSA, 2026</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&amp;logo=numpy&amp;logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&amp;logo=scipy&amp;logoColor=white" alt="SciPy"/>
  <img src="https://img.shields.io/badge/Matplotlib-7952A3?style=flat-square" alt="Matplotlib"/>
  <img src="https://img.shields.io/badge/DSP-FFT%20%7C%20STFT-7952A3?style=flat-square" alt="FFT e STFT"/>
</p>

## Sobre o projeto

Aplicação de técnicas de processamento digital de sinais à separação aproximada de tuba e flautim e à redução de ruído em uma gravação musical. O projeto integra análise no domínio da frequência, projeto e discretização de filtros, implementação computacional e avaliação quantitativa dos resultados. As etapas implementadas estão sintetizadas na tabela a seguir.

<table align="center">
  <thead><tr><th>Etapa</th><th>Implementação</th></tr></thead>
  <tbody>
    <tr><td>Análise espectral</td><td>FFT e estimativa de potência por Welch</td></tr>
    <tr><td>Separação de instrumentos</td><td>Filtros IIR Butterworth passa-baixas e passa-altas</td></tr>
    <tr><td>Discretização</td><td>Transformação bilinear e cascatas de biquads</td></tr>
    <tr><td>Redução de ruído</td><td>Subtração espectral de potência via STFT</td></tr>
    <tr><td>Avaliação</td><td>Relação sinal-ruído (SNR) e análise espectral</td></tr>
  </tbody>
</table>

## Fluxo de processamento

O diagrama a seguir apresenta as etapas de separação dos instrumentos (Sinal 1) e redução de ruído (Sinal 2).

<p align="center">
  <img src="assets/fluxo_processamento.png" width="800" alt="Fluxo de separação por filtros Butterworth e redução de ruído por subtração espectral"/>
</p>

Os dois sinais de entrada correspondem à mesma composição musical, sendo o segundo contaminado por ruído. Os arquivos estão alinhados temporalmente e possuem 936.048 amostras, duração de 19,501 s, taxa de 48 kHz e formato mono WAV PCM de 16 bits.

## Desenvolvimento e implementação

### Análise espectral

A FFT unilateral, com janela de Hann, permitiu identificar os grupos de frequências dominantes. A densidade espectral de potência (DSP), estimada pelo método de Welch, indicou uma faixa de baixa energia entre 800 e 1.100 Hz, utilizada para dimensionar os filtros de separação. O gráfico a seguir evidencia os grupos espectrais e a região de transição.

<p align="center">
  <img src="assets/analise_espectral.png" width="800" alt="Espectro dos dois sinais e região de transição de 800 a 1100 Hz"/>
</p>

A tabela apresenta a distribuição percentual da potência estimada por Welch nas três regiões espectrais.

<table align="center">
  <thead><tr><th>Faixa de frequência</th><th>Potência no sinal composto original</th></tr></thead>
  <tbody>
    <tr><td>Abaixo de 800 Hz</td><td align="right">69,104%</td></tr>
    <tr><td>800 a menos de 1.100 Hz</td><td align="right">0,022%</td></tr>
    <tr><td>A partir de 1.100 Hz</td><td align="right">30,874%</td></tr>
  </tbody>
</table>

### Separação de instrumentos

Os filtros Butterworth foram projetados no domínio analógico, discretizados pela transformação bilinear com pré-compensação de frequência e implementados em cascatas de seis seções de segunda ordem (SOS).

O filtro passa-baixas preserva predominantemente o registro grave da tuba; o passa-altas, o registro agudo do flautim. A tabela reúne as especificações adotadas e os parâmetros do projeto.

<table align="center">
  <thead><tr><th>Parâmetro</th><th>Valor de projeto</th></tr></thead>
  <tbody>
    <tr><td>Ordem dos filtros</td><td align="right">12</td></tr>
    <tr><td>Frequência de corte digital</td><td align="right">938,14 Hz</td></tr>
    <tr><td>Faixa de transição</td><td align="right">800–1.100 Hz</td></tr>
    <tr><td>Atenuação máxima na banda passante (meta)</td><td align="right">0,5 dB</td></tr>
    <tr><td>Atenuação mínima na banda de rejeição (meta)</td><td align="right">15 dB</td></tr>
    <tr><td>Atenuação nas bordas de passagem (calculada)</td><td align="right">0,093 dB</td></tr>
    <tr><td>Atenuação nas bordas de rejeição (calculada)</td><td align="right">16,73 dB</td></tr>
    <tr><td>Raio máximo dos polos digitais</td><td align="right">0,984137</td></tr>
  </tbody>
</table>

A avaliação da separação é fundamentada na resposta em frequência dos filtros e na densidade espectral de potência das saídas, apresentadas no gráfico a seguir.

<p align="center">
  <img src="assets/separacao_instrumentos.png" width="800" alt="Resposta em frequência dos filtros e densidade espectral das saídas de tuba e flautim"/>
</p>

Em relação às mesmas bandas do sinal composto original, a potência residual na saída grave a partir de 1.100 Hz diminuiu 32,23 dB, e na saída aguda abaixo de 800 Hz, 53,71 dB. Essas medidas quantificam a supressão por banda, não a pureza das fontes individuais.

### Redução de ruído

A subtração espectral de potência utiliza a STFT para estimar e atenuar componentes associados ao piso de ruído, com reconstrução do sinal pela transformada inversa. O piso é estimado na banda acima de 16 kHz, nos primeiros 60% da gravação.

A configuração selecionada entre 18 combinações foi uma janela Hann de 4.096 amostras, sobreposição de 75% e fator de subtração 4. Os 40% finais foram reservados para verificação temporal, sem reajustar os parâmetros.

Como referência convencional, foi utilizado um filtro passa-baixas Butterworth de 6ª ordem, com corte em 2.200 Hz e aplicação nos dois sentidos.

## Resultados experimentais

O gráfico a seguir compara as densidades espectrais e a relação sinal-ruído dos métodos avaliados, utilizando o sinal original como referência.

<p align="center">
  <img src="assets/reducao_ruido.png" width="800" alt="Comparação de densidades espectrais e SNR dos métodos de redução de ruído"/>
</p>

A tabela apresenta a SNR da gravação completa e do trecho reservado para verificação.

<table align="center">
  <thead><tr><th>Método</th><th>SNR — áudio completo</th><th>SNR — 40% finais</th></tr></thead>
  <tbody>
    <tr><td>Sem filtragem</td><td align="right">11,71 dB</td><td align="right">9,03 dB</td></tr>
    <tr><td>Butterworth convencional</td><td align="right">18,25 dB</td><td align="right">17,36 dB</td></tr>
    <tr><td>Subtração espectral</td><td align="right"><b>20,34 dB</b></td><td align="right"><b>19,56 dB</b></td></tr>
  </tbody>
</table>

A subtração espectral obteve um ganho de SNR de **8,64 dB**, reduzindo em **86,3%** a energia do erro em relação à entrada contaminada. Na gravação completa, apresentou vantagem de 2,09 dB sobre o Butterworth convencional avaliado.

A comparação foi feita na mesma escala PCM16, com o Sinal 1 como referência e sem normalização independente de amplitude.

### Validação numérica complementar

Após a entrega acadêmica, foi avaliada a sensibilidade da implementação em cascatas SOS à precisão aritmética. Comparou-se a saída do filtro em precisão simples (float32) com a saída em precisão dupla (float64), mantida como referência numérica, antes da conversão para PCM16. A tabela apresenta o erro RMS e o erro absoluto máximo, em unidades de amplitude normalizada.

<table align="center">
  <thead><tr><th>Filtro</th><th>Erro RMS</th><th>Erro absoluto máximo</th></tr></thead>
  <tbody>
    <tr><td>Passa-baixas</td><td align="right">1,168 × 10⁻⁶</td><td align="right">1,390 × 10⁻⁵</td></tr>
    <tr><td>Passa-altas</td><td align="right">3,710 × 10⁻⁷</td><td align="right">2,809 × 10⁻⁶</td></tr>
  </tbody>
</table>

O erro RMS corresponde à raiz da média do quadrado da diferença entre as duas saídas. Trata-se de uma comparação de precisão numérica, não de erro de separação ou de uma estimativa do erro absoluto em relação à solução exata.

### Atraso de grupo

Os filtros IIR de separação apresentam fase não linear. O atraso de grupo foi calculado pela derivada negativa da fase em relação à frequência angular, por diferença central de ±0,1 Hz. A tabela reúne os valores em frequências representativas dos registros preservados, reproduzidos na revisão do portfólio.

<table align="center">
  <thead><tr><th>Filtro</th><th>Frequência</th><th>Atraso de grupo</th></tr></thead>
  <tbody>
    <tr><td>Passa-baixas</td><td align="right">92,87 Hz</td><td align="right">1,30 ms</td></tr>
    <tr><td>Passa-baixas</td><td align="right">330,50 Hz</td><td align="right">1,36 ms</td></tr>
    <tr><td>Passa-altas</td><td align="right">1.166,71 Hz</td><td align="right">1,20 ms</td></tr>
    <tr><td>Passa-altas</td><td align="right">1.563,82 Hz</td><td align="right">0,55 ms</td></tr>
  </tbody>
</table>

Os valores caracterizam o atraso dependente da frequência dos filtros, não a latência de execução do sistema. Os testes estão disponíveis em [validação complementar](src/validacao.py) e nas [medidas numéricas](resultados/validacao_numerica.csv) e de [atraso de grupo](resultados/atraso_grupo.csv).

## Demonstração em áudio

A tabela reúne os arquivos de entrada e as saídas, permitindo comparação auditiva complementar à avaliação espectral.

<table align="center">
  <thead><tr><th>Gravação</th><th>Arquivo WAV</th></tr></thead>
  <tbody>
    <tr><td>Sinal composto original</td><td><a href="audios/originais/Sinal1.wav">Ouvir / baixar</a></td></tr>
    <tr><td>Saída grave — tuba</td><td><a href="audios/processados/tuba.wav">Ouvir / baixar</a></td></tr>
    <tr><td>Saída aguda — flautim</td><td><a href="audios/processados/flautim.wav">Ouvir / baixar</a></td></tr>
    <tr><td>Sinal composto com ruído</td><td><a href="audios/originais/Sinal2.wav">Ouvir / baixar</a></td></tr>
    <tr><td>Butterworth convencional</td><td><a href="audios/processados/sinal2_butterworth_comparacao.wav">Ouvir / baixar</a></td></tr>
    <tr><td>Subtração espectral</td><td><a href="audios/processados/sinal2_filtrado.wav">Ouvir / baixar</a></td></tr>
  </tbody>
</table>

Os arquivos mantêm a escala de amplitude do processamento original. Recomenda-se o uso de fones de ouvido para comparar os registros graves.

## Reprodução computacional

No terminal, a partir da raiz do repositório, com Python 3.12:

```bash
python -m pip install -r requirements.txt
python src/filtros.py audios/originais/Sinal1.wav audios/originais/Sinal2.wav --saida resultados/reproducao
python src/comparacao.py audios/originais/Sinal1.wav audios/originais/Sinal2.wav --saida resultados/reproducao
python src/complementos.py --saida resultados/reproducao/figuras
python src/visuais.py --processados resultados/reproducao --saida resultados/reproducao/visuais
python src/validacao.py --saida resultados/reproducao
```

Os scripts exportam os WAVs, as figuras e as medidas experimentais. Os quatro WAVs processados foram reproduzidos byte a byte a partir dos sinais da entrega acadêmica durante a revisão do portfólio.

## Limitações

A separação por bandas é aproximada, pois harmônicos dos instrumentos podem compartilhar frequências. A avaliação da redução de ruído foi realizada sobre as duas gravações da atividade, incluindo uma verificação temporal na mesma gravação; não comprova generalização para outros sinais ou superioridade universal sobre filtros convencionais. O processamento foi realizado sobre gravações armazenadas. Não foram medidos tempo de execução por amostra, latência de ponta a ponta ou desempenho em aquisição ao vivo; portanto, não se afirma operação em tempo real.

## Autoria

Projeto desenvolvido na disciplina **Processamento Digital de Sinais**, curso de Engenharia de Computação — Universidade Federal Rural do Semi-Árido (UFERSA), 2026.2.

- Stheffany da Câmara Guilhermino — [@cstherg](https://github.com/cstherg)
- Karllos Eduardo de Lima Costa

Docente: Profª. Sâmara de Cavalcante Paiva.

## Referência técnica

BOLL, S. F. Suppression of acoustic noise in speech using spectral subtraction. IEEE Transactions on Acoustics, Speech, and Signal Processing, 1979. [DOI: 10.1109/TASSP.1979.1163209](https://doi.org/10.1109/TASSP.1979.1163209).
