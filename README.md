# Etapa 1: identificação de instrumentos (surdo, tamborim, caixa)

Dependências: `pip install numpy scipy scikit-learn matplotlib soundfile joblib`

## Dados
Um instrumento por gravação, mono, 44,1 kHz, .wav, sem saturação. Duas pastas separadas:

    dados/calibracao/{surdo,tamborim,caixa}/*.wav   ajuste do modelo
    dados/avaliacao/{surdo,tamborim,caixa}/*.wav    tomadas diferentes, só para medir

Varie intensidade, andamento, posição do microfone e executante entre tomadas.
Os tipos de toque (aberto, abafado, aro) que a bateria usa devem aparecer na calibração.

## Comandos
    python identificacao.py demo          # dados sintéticos, só prova que o código roda
    python identificacao.py treinar --calib dados/calibracao --aval dados/avaliacao --saida resultados
    python identificacao.py classificar --modelo resultados/modelo.joblib --audio teste.wav

## Saídas (resultados/)
- espectrograma_por_instrumento.png, envoltoria_espectral.png, dispersao_atributos.png
- matriz_confusao.png e relatório no terminal
- modelo.joblib: classificador escolhido + nomes dos atributos
- templates.npz: espectro médio por instrumento na grade da STFT (2048), ponto de partida da separação

## Entrega para a próxima etapa
Separação de misturas: usar `templates.npz` (ou os golpes de calibração) como bases de uma NMF supervisionada.
Para ter verdade de referência, criar misturas somando gravações isoladas, e medir a separação (SDR) contra elas.

## Fora do escopo desta etapa
Comparação quantitativa dos detectores (precisão/revocação, erro temporal), padrões rítmicos, interface.
