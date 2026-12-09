## Versão da apresentação de 9 de dezembro

Use `python servidor.py --port 8770` e abra http://localhost:8770. No menu Separar, há dois casos controlados e cinco casos externos. Selecione e clique em Separar instrumentos no Python. A primeira execução aprende o dicionário NMF; as seguintes o reutilizam, mas recalculam a separação do áudio.

Os externos são trechos de até 15 s dos cinco MP4 fornecidos pelo grupo no Drive. Nomes, hashes, autores exibidos quando legíveis e cortes estão em `documentacao/casos_externos.json`. Os instrumentos não foram anotados independentemente. A NMF sempre gera três estimativas; energia ou nome da faixa não prova que aquele instrumento esteja presente. Alguns vídeos contêm fala e instrumentos fora das classes de treino. O teste não estima acurácia de separação.

A pasta de trabalho anterior do Claude foi preservada. Para os sete casos consolidados, use esta versão. `documentacao/validacao_sete_casos.json` registra as execuções reais pelo mesmo processamento utilizado no servidor.

# Interface interativa e comparação de ritmos

A interface usa as gravações reais do grupo e reúne identificação, escuta das faixas separadas e comparação de ataques rítmicos. Os scripts originais de identificação e separação continuam disponíveis abaixo.

## Abrir a interface

Com Python e as dependências científicas instalados, na pasta do repositório:

```sh
python servidor.py
```

Abra http://localhost:8768 no navegador. No Windows, também é possível executar `Abrir interface.cmd`. Não abra o HTML diretamente por `file://`: o carregamento dos áudios requer o servidor local. Na primeira execução, crie o ambiente e instale requirements-lock.txt conforme abaixo. O servidor estático http.server não executa análises.

- **Identificar:** escolha uma gravação solo e clique em Identificar instrumentos no Python. Após o processamento, reproduza e confira os rótulos previstos por ataque.
- **Separar:** selecione a mistura e clique em Separar instrumentos no Python. Aguarde a NMF; depois alterne entre mistura original e faixas NMF; ajuste ganho, solo e silêncio de cada faixa.
- **Comparar:** clique em Analisar os dois áudios no Python para detectar os ataques, revise a referência e compare. Escolha duas tomadas do mesmo instrumento e do mesmo exercício. A confirmação de referência revisada deve refletir uma revisão real do grupo. A comparação alinha o primeiro ataque e usa tolerância de 80 ms, sem normalizar andamento.
- **Explorar o som:** A/B no mesmo ponto, espectros sobrepostos, ondas e espectrogramas com escalas comuns, repetição de trecho e medidas RMS. Os dois gráficos permanecem visíveis quando se alterna a escuta.

### O que significa o filtro A/B

Filtro adicional de escuta: passa-altas e passa-baixas de segunda ordem em cascata, Q linear de 1/sqrt(2), sem compensação de volume. A API Web Audio recebe Q em dB nesses dois tipos; o código converte com `20*log10(Q)`. A mesma configuração é usada na escuta e no cálculo offline. As medidas RMS abrangem a gravação inteira ou o trecho em repetição, antes do volume geral; não representam qualidade musical nem acurácia. A energia percentual é relativa à energia original no mesmo intervalo.

Este filtro não é a separação NMF nem altera a classificação salva. “Original” significa sem esse filtro extra; se a fonte escolhida for “Faixas separadas”, ela já passou pela NMF. A reprodução a partir do meio de um arquivo pode ter um breve transitório de filtro diferente do cálculo offline contínuo.

## Casos reais (vídeos da internet)

A aba **Separar** mostra dois tipos de mistura:

- **Controlado:** `samba mix.wav` e `seco mix.wav`, gravados pelo grupo no mesmo ambiente da calibração.
- **Caso real:** áudio extraído de vídeos da internet com os instrumentos tocando juntos, gravados com outros instrumentos, músicos, microfones e salas. Servem para ver como o método reage fora das condições de calibração.

Para adicionar um caso real (requer `ffmpeg` no PATH):

```sh
python adicionar_caso_real.py video.mp4 --nome "real1 surdo e tamborim" --fonte "https://link-do-video" --instrumentos surdo tamborim --inicio 30 --fim 60
```

O script extrai o áudio (mono, 44,1 kHz), salva em `Dados/avaliacao/` e registra a gravação em `interface/dados/manifesto.json` com o link e os instrumentos presentes. Reinicie o servidor e escolha o caso na aba Separar. A interface mostra a porcentagem de energia de cada faixa e se o instrumento está presente no vídeo: energia numa faixa de instrumento ausente indica vazamento. Prefira trechos de até 60 s.

## Reproduzir o processamento

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements-lock.txt
python experimentos.py
python exportar_interface.py
python -m unittest testar testar_servidor -v
```

`experimentos.py` gera o modelo local e a validação cruzada por arquivo. `exportar_interface.py` regenera `interface/dados/manifesto.json` e os WAVs. Execute somente modelos joblib gerados por vocês ou de origem confiável. A exportação estática permanece para reprodução histórica. O servidor integrado prepara seus modelos a partir dos áudios de calibração, sem carregar os modelos joblib recebidos.

Para verificar a lógica JavaScript (Node.js):

```sh
cd interface
node testar-audio.cjs
```

A interface técnica anterior em Streamlit permanece disponível com `python -m streamlit run app.py`. Para ela, gere antes o modelo com `python experimentos.py`.

## Limites e pendências de avaliação

- A interface executa identificação e separação no servidor Python local para as gravações existentes do grupo. O classificador e o dicionário NMF são preparados uma vez por sessão; os sinais selecionados são analisados a cada clique. Não usa eventos ou faixas pré-calculados como fallback. A comparação de tempos e os filtros são feitos no navegador.
- Cada execução salva seu resultado JSON e WAVs em interface/execucoes/<id>, com hash do original, duração do processamento e avisos. Esta pasta é ignorada pelo Git.
- Não há captura ao vivo nem upload arbitrário: o catálogo restringe a entrada aos oito arquivos do grupo.
- As seis tomadas também foram usadas no ajuste do classificador. A validação de desenvolvimento separa arquivos entre treino e validação; não é avaliação final independente nem mede a revocação do detector.
- As faixas NMF são estimativas e podem conter vazamento entre instrumentos. Na exportação local, o aprendizado do dicionário atingiu o limite de 300 iterações com avisos de convergência. O erro de reconstrução não mede isolamento de cada instrumento.
- Ainda são necessárias referências musicais revisadas, execuções corretas/incorretas do mesmo exercício e metadados de aquisição confirmados pelo grupo. Não presumir que “samba” e “seco” representam o mesmo exercício.
- Esta atualização de software não substitui o artigo final, os dados de identificação dos integrantes e as evidências da apresentação.

---

# Bateria em Sintonia

Projeto de Processamento Digital de Sinais: identificar e separar três instrumentos de bateria de escola de samba (**surdo**, **tamborim** e **caixa**) a partir de gravações de áudio.

O trabalho tem duas etapas, cada uma em um script Python:

| Etapa | Script | Resumo |
|---|---|---|
| 1. Identificação | `identificacao.py` | Com um instrumento por gravação, detecta os golpes, extrai atributos espectrais/temporais e classifica cada golpe. |
| 2. Separação | `separacao.py` | Dada uma mistura dos três instrumentos, gera três áudios, um com a faixa de cada instrumento. |

## Estrutura de pastas

```
Bateria em Sintonia/
├── identificacao.py
├── separacao.py
├── dados/
│   ├── calibracao/      # gravações de um instrumento só, usadas para ajustar os modelos
│   └── avaliacao/       # tomadas separadas (para medir) e misturas (para separar)
├── resultados/          # gerado por identificacao.py treinar
└── separados/           # gerado por separacao.py
```

Os arquivos de calibração podem ficar soltos em `dados/calibracao/`, desde que o nome contenha o instrumento (`surdo`, `tamborim`, `tambuca` ou `caixa`), ou dentro de subpastas `surdo/`, `tamborim/` e `caixa/`. Formatos aceitos: `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`.

Calibração usada até agora:

| Arquivo | Instrumento | Golpes detectados |
|---|---|---|
| caixa samba.mp3 | caixa | 69 |
| caixa x 360.mp3 | caixa | 12 |
| surdo samba.mp3 | surdo | 23 |
| surdo seco seco seco.mp3 | surdo | 3 |
| tamborim samba.wav | tamborim | 47 |
| tambuca sequinho .mp3 | tamborim | 3 |

## Dependências

```
pip install numpy scipy soundfile matplotlib scikit-learn joblib
```

## Etapa 1: identificação (`identificacao.py`)

**Parâmetros de análise:** áudio convertido para mono e 44,1 kHz; STFT com janela de 2048 amostras e avanço de 256.

**Detecção de golpes.** Usa fluxo espectral (ou, opcionalmente, subida da energia em dB). Os candidatos são picos da novidade acima de um limiar baseado em mediana + k·MAD, refinados no tempo com um envelope de 1 ms. Cada candidato é validado: a potência logo após o ataque precisa superar a de antes em 8 dB e o pico não pode estar mais de 28 dB abaixo do maior pico do arquivo. Isso elimina disparos duplicados na cauda de um golpe e eventos fracos.

**Atributos de cada golpe (31):**
- energia relativa em 24 bandas em escala logarítmica (40 Hz a 16 kHz);
- centroide, largura, rolloff de 85 %, planura espectral, frequência do pico grave (30 a 400 Hz), inclinação do decaimento (dB/s) e centroide dos primeiros 20 ms.

**Classificação.** São comparados três modelos, todos com padronização dos atributos: centroide mais próximo, kNN (k = 5) e SVM com kernel RBF. A escolha usa validação cruzada agrupada por tomada. O melhor modelo é treinado com toda a calibração.

**Resultado atual (validação cruzada na calibração):**

| Modelo | F1 macro |
|---|---|
| centroide mais próximo (escolhido) | 0,880 |
| SVM RBF | 0,748 |
| kNN (k = 5) | 0,664 |

**Saídas** em `resultados/`: `modelo.joblib`, `templates.npz` (espectro médio por instrumento) e os gráficos `espectrograma_por_instrumento.png`, `envoltoria_espectral.png` e `dispersao_atributos.png`. Se houver tomadas de avaliação válidas, também sai `matriz_confusao.png`.

**Uso:**
```
python identificacao.py demo
python identificacao.py treinar --calib dados/calibracao --aval dados/avaliacao --saida resultados
python identificacao.py classificar --modelo resultados/modelo.joblib --audio teste.wav
```
O comando `demo` gera dados sintéticos e roda tudo, só para testar o código.

## Etapa 2: separação (`separacao.py`)

**Método: NMF supervisionada com máscaras de Wiener.**
1. **Dicionário.** Para cada instrumento, o espectrograma de magnitude das gravações de calibração (só os quadros com som) é fatorado por NMF em K padrões espectrais (padrão: 8).
2. **Ativações.** Na mistura, os padrões ficam fixos e se estima, por atualizações multiplicativas (divergência KL), quanto cada padrão está ativo em cada instante.
3. **Máscaras.** A contribuição de cada instrumento em cada ponto tempo-frequência vira uma máscara suave (razão de potências). As três máscaras somam 1, então as três faixas somam de volta a mistura.
4. **Reconstrução.** Máscara × STFT complexa da mistura → STFT inversa → `.wav`. As três faixas usam a mesma escala, o que preserva os níveis relativos.

**Uso:**
```
python separacao.py --calib dados/calibracao --mix "dados/avaliacao/samba mix.wav" --saida separados
python separacao.py --calib dados/calibracao --mix dados/avaliacao --saida separados
```
`--mix` aceita arquivos e pastas; `--k` muda o número de padrões por instrumento e `--iter` o número de iterações.

**Saídas** em `separados/`, para cada mistura: `<nome>_surdo.wav`, `<nome>_tamborim.wav`, `<nome>_caixa.wav` e `<nome>_separacao.png` (forma de onda da mistura e das três faixas).

**Teste em dados sintéticos** (mistura montada com golpes simulados e verdade conhecida), SI-SDR por instrumento:

| Instrumento | Mistura crua | Separado |
|---|---|---|
| surdo | 4,1 dB | 23,3 dB |
| tamborim | −10,4 dB | 15,1 dB |
| caixa | −6,1 dB | 15,7 dB |

Esse teste só mostra que o código funciona. Não vale como resultado do projeto.

## Misturas disponíveis

Em `dados/avaliacao/`: `mix samba.mp3`, `samba mix.wav` e `seco mix.wav`.
- `samba mix`: os três instrumentos tocando samba.
- `seco mix`: batidas secas aleatórias.

## Limitações e pendências

- **Avaliação do classificador não foi feita.** As misturas em `dados/avaliacao/` não servem para isso, porque a avaliação precisa de tomadas de um instrumento só, diferentes das de calibração, em `dados/avaliacao/<instrumento>/`.
- **O F1 de 0,880 é frágil.** Há apenas 2 gravações por instrumento, e duas delas têm só 3 golpes (`surdo seco seco seco` e `tambuca sequinho`). Gravar mais tomadas melhora a validação.
- **A separação ainda não foi validada com os áudios reais.** Falta ouvir as faixas geradas e conferir se tamborim e caixa vazam um no outro (ambos ocupam faixas parecidas nos agudos). Se vazarem, o primeiro ajuste é aumentar `--k`.
- **Dúvida em aberto:** `mix samba.mp3` e `samba mix.wav` são gravações diferentes ou a mesma em dois formatos? E foram gravadas com os mesmos instrumentos e no mesmo ambiente da calibração? Quanto mais diferente a gravação, pior a separação.
- Sem a verdade de cada faixa nas misturas reais, a qualidade da separação só pode ser avaliada de forma subjetiva (escuta) ou pela energia de cada faixa.
