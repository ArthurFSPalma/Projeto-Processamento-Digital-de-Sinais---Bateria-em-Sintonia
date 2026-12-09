"""Bateria em Sintonia | etapa de IDENTIFICACAO de instrumentos (surdo, tamborim, caixa).

Escopo desta etapa: dado um audio com UM instrumento por vez, detectar os golpes,
extrair caracteristicas espectrais/temporais e classificar cada golpe. Tambem gera
os espectrogramas e graficos de calibracao e exporta modelos e templates espectrais
para a etapa seguinte (separacao de misturas), que fica com outra parte da equipe.

Estrutura esperada dos dados (um instrumento por gravacao, mono ou estereo, .wav/.mp3):
    dados/calibracao/{surdo,tamborim,caixa}/   usados para ajustar o modelo
    dados/avaliacao/{surdo,tamborim,caixa}/    tomadas separadas, so para medir

Uso:
    python identificacao.py demo
    python identificacao.py treinar --calib dados/calibracao --aval dados/avaliacao --saida resultados
    python identificacao.py classificar --modelo resultados/modelo.joblib --audio teste.wav
"""
import argparse
import hashlib
import math
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import scipy.signal as sig
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ---------------------------------------------------------------- parametros
CLASSES = ["surdo", "tamborim", "caixa"]
FS = 44100                 # taxa de amostragem de trabalho (proposta: 44,1 kHz)
NFFT = 2048                # janela da STFT (proposta: 2048 amostras)
HOP = 256                  # avanco (proposta: 256 amostras)
PRE = 0.005                # s antes do ataque incluidos no golpe
JANELA_MAX = 0.150         # s: duracao maxima analisada por golpe
JANELA_MIN = 0.040         # s: duracao minima analisada por golpe
BANDAS_HZ = np.geomspace(40, 16000, 25)   # 24 bandas em escala logaritmica
EXTENSOES = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}   # mp3/m4a exigem libsndfile >= 1.1
NFFT_GOLPE = 8192          # FFT do golpe inteiro (resolucao de 5 Hz)
NOMES_FEAT = ([f"banda_{int(a)}Hz" for a in BANDAS_HZ[:-1]] +
              ["log_centroide", "log_largura", "log_rolloff85", "flatness_dB",
               "log_f_pico_grave", "inclinacao_dB_s", "log_centroide_ataque"])


# ---------------------------------------------------------------- entrada
def carregar_audio(caminho):
    x, fs = sf.read(str(caminho), always_2d=True)
    x = x.mean(axis=1)
    if fs != FS:
        g = math.gcd(int(fs), FS)
        x = sig.resample_poly(x, FS // g, int(fs) // g)
    return x.astype(np.float64)


def stft_mag(x, nperseg=NFFT, hop=HOP):
    f, t, Z = sig.stft(x, FS, window="hann", nperseg=nperseg,
                       noverlap=nperseg - hop, boundary=None, padded=False)
    return f, t, np.abs(Z)


# ---------------------------------------------------------------- deteccao de golpes
def detectar_ataques(x, metodo="fluxo", k=6.0, frac=0.15, dist_min=0.06,
                     delta_dB=8.0, nivel_min_dB=-28.0):
    """Retorna instantes (em amostras) dos ataques.

    metodo="fluxo": fluxo espectral (soma das subidas positivas do espectro em log).
    metodo="energia": subida positiva da energia em dB.
    1) candidatos: picos da novidade acima de max(mediana + k*MAD, frac*percentil 99);
    2) refino no tempo (envelope de 1 ms);
    3) validacao: a potencia (janela de 12 ms) logo apos o ataque precisa superar em delta_dB a
       potencia logo antes (15 ms a 2 ms), e o pico precisa estar acima de nivel_min_dB
       em relacao ao maior pico do arquivo. Isso elimina disparos duplicados na cauda de
       um mesmo golpe e eventos fracos (ruido de sala, fala).
    A comparacao quantitativa dos dois metodos (precisao/revocacao) nao esta aqui.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Audio deve ser mono e conter apenas amostras finitas")
    if len(x) < NFFT + HOP or np.max(np.abs(x)) < 1e-7:
        return np.array([], dtype=int)
    _, t, S = stft_mag(x)
    if metodo == "fluxo":
        L = np.log1p(S / (0.01 * S.max() + 1e-12))
        nov = np.maximum(np.diff(L, axis=1), 0).sum(axis=0)
    elif metodo == "energia":
        E = 10 * np.log10((S ** 2).sum(axis=0) + 1e-12)
        nov = np.maximum(np.diff(E), 0)
    else:
        raise ValueError("metodo deve ser 'fluxo' ou 'energia'")
    nov = np.concatenate([[0.0], nov])
    med = np.median(nov)
    mad = np.median(np.abs(nov - med))
    limiar = max(med + k * mad, frac * np.percentile(nov, 99))
    picos, _ = sig.find_peaks(nov, height=limiar, distance=max(1, int(dist_min * FS / HOP)))
    env = np.convolve(np.abs(x), np.ones(44) / 44, mode="same")   # refino fino do instante
    cs = np.concatenate([[0.0], np.cumsum(x ** 2)])

    def pot(i0, i1):                      # potencia media em [i0, i1)
        i0, i1 = max(0, min(len(x), i0)), max(0, min(len(x), i1))
        if i1 <= i0:
            return 1e-14
        return (cs[i1] - cs[i0]) / max(1, i1 - i0) + 1e-14

    jan = int(0.012 * FS)                 # >= 1 periodo de um surdo grave: tira a oscilacao da portadora
    pot_global = np.convolve(x ** 2, np.ones(jan) / jan, mode="same").max() + 1e-14
    saida = []
    for p in picos:
        c = int(t[p] * FS)
        a, b = max(0, c - NFFT // 2), min(len(x), c + NFFT // 2)
        seg = env[a:b]
        if len(seg) == 0:
            continue
        i = a + int(np.argmax(seg >= 0.2 * seg.max()))
        antes = pot(i - int(0.015 * FS), i - int(0.002 * FS))
        depois = max(pot(i + k * int(0.003 * FS), i + k * int(0.003 * FS) + jan) for k in range(9))
        if 10 * np.log10(depois / antes) < delta_dB:
            continue
        if 10 * np.log10(depois / pot_global) < nivel_min_dB:
            continue
        saida.append(i)
    return np.array(sorted(set(saida)), dtype=int)


# ---------------------------------------------------------------- caracteristicas
def recortar_golpes(x, ataques):
    """Lista de (i0, i1) por golpe, limitada pelo proximo ataque."""
    golpes = []
    for n, a in enumerate(ataques):
        i0 = max(0, a - int(PRE * FS))
        i1 = min(len(x), a + int(JANELA_MAX * FS))
        if n + 1 < len(ataques):
            i1 = min(i1, ataques[n + 1] - int(PRE * FS))
        i1 = max(i1, min(len(x), i0 + int(JANELA_MIN * FS)))
        golpes.append((i0, i1))
    return golpes


def _espectro(seg, nfft=NFFT_GOLPE):
    P = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=nfft)) ** 2
    return np.fft.rfftfreq(nfft, 1 / FS), P + 1e-18


def caracteristicas(seg):
    f, P = _espectro(seg)
    idx = np.digitize(f, BANDAS_HZ) - 1
    e = np.array([P[idx == b].sum() for b in range(len(BANDAS_HZ) - 1)])
    bandas_dB = 10 * np.log10(e / e.sum() + 1e-12)          # envoltoria relativa: ignora o volume
    cent = (f * P).sum() / P.sum()
    larg = math.sqrt(((f - cent) ** 2 * P).sum() / P.sum())
    roll = f[np.searchsorted(np.cumsum(P) / P.sum(), 0.85)]
    m = (f >= 100) & (f <= 16000)
    flat = 10 * np.log10(np.exp(np.mean(np.log(P[m]))) / np.mean(P[m]))
    g = (f >= 30) & (f <= 400)
    f_grave = f[g][np.argmax(P[g])]
    # inclinacao do decaimento (dB/s): ajuste linear do envelope RMS (blocos de 2 ms) a partir do pico
    bl = int(0.002 * FS)
    nb = len(seg) // bl
    rms = np.sqrt((seg[:nb * bl].reshape(nb, bl) ** 2).mean(axis=1)) + 1e-9
    env = 20 * np.log10(rms / rms.max())
    k0 = int(np.argmax(env))
    if nb - k0 >= 5:
        incl = np.polyfit(np.arange(nb - k0) * bl / FS, env[k0:], 1)[0]
    else:
        incl = -2000.0
    _, Pa = _espectro(seg[:int(0.020 * FS)], nfft=2048)
    fa = np.fft.rfftfreq(2048, 1 / FS)
    cent_a = (fa * Pa).sum() / Pa.sum()
    return np.concatenate([bandas_dB, [math.log10(cent), math.log10(larg + 1), math.log10(roll + 1),
                                       flat, math.log10(f_grave), incl, math.log10(cent_a)]])


ALIAS = {"surdo": "surdo", "tamborim": "tamborim", "tambuca": "tamborim", "caixa": "caixa"}


def _hash(caminho):
    return hashlib.sha1(Path(caminho).read_bytes()).hexdigest()


def listar_audios(raiz):
    """[(classe, caminho)]: arquivos em raiz/<classe>/ ou soltos em raiz/ (classe pelo nome do arquivo)."""
    raiz = Path(raiz)
    achados = []
    for c in CLASSES:
        if (raiz / c).is_dir():
            achados += [(c, a) for a in sorted((raiz / c).iterdir()) if a.suffix.lower() in EXTENSOES]
    for a in sorted(raiz.iterdir()):
        if a.is_file() and a.suffix.lower() in EXTENSOES:
            nome = a.name.lower()
            cls = next((v for k, v in ALIAS.items() if k in nome), None)
            if cls:
                achados.append((cls, a))
            else:
                print(f"  AVISO: nao sei o instrumento de {a.name}; ponha em {raiz}/<instrumento>/")
    return achados


def carregar_conjunto(raiz, metodo="fluxo", excluir=None):
    """Percorre raiz e devolve a lista de golpes com seus atributos.

    excluir: conjunto de hashes de arquivos (ex.: os da calibracao). Arquivos identicos sao ignorados,
    porque avaliar com os mesmos dados do treino nao mede nada."""
    golpes = []
    audios = listar_audios(raiz)
    if not audios:
        print(f"  AVISO: nenhum audio encontrado em {raiz}")
    for c, arq in audios:
        if excluir and _hash(arq) in excluir:
            print(f"  IGNORADO {c}/{arq.name}: identico a um arquivo da calibracao")
            continue
        x = carregar_audio(arq)
        ataques = detectar_ataques(x, metodo)
        for n, (a, (i0, i1)) in enumerate(zip(ataques, recortar_golpes(x, ataques))):
            seg = x[i0:i1]
            golpes.append(dict(classe=c, take=f"{c}/{arq.name}", idx=n, t=a / FS, seg=seg,
                               feat=caracteristicas(seg)))
        print(f"  {c}/{arq.name}: {len(ataques)} golpes")
    return golpes


def matriz(golpes):
    return (np.array([g["feat"] for g in golpes]), np.array([g["classe"] for g in golpes]),
            np.array([g["take"] for g in golpes]))


# ---------------------------------------------------------------- graficos
def graficos_calibracao(golpes, pasta):
    cores = dict(surdo="tab:red", tamborim="tab:green", caixa="tab:blue")
    # 1) espectrograma medio do golpe alinhado no ataque
    fig, eixos = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    n = int((JANELA_MAX + PRE) * FS)
    for ax, c in zip(eixos, CLASSES):
        acc = []
        for g in (g for g in golpes if g["classe"] == c):
            s = np.zeros(n)
            s[:min(n, len(g["seg"]))] = g["seg"][:n]
            f, t, Z = sig.stft(s, FS, nperseg=1024, noverlap=896)
            acc.append(np.abs(Z) ** 2)
        M = 10 * np.log10(np.mean(acc, axis=0) + 1e-14)
        im = ax.pcolormesh(t * 1000, f[1:], M[1:] - M.max(), vmin=-80, vmax=0, shading="auto")
        ax.set_yscale("log"); ax.set_ylim(40, 16000)
        ax.set_title(f"{c} (n={len(acc)} golpes)"); ax.set_xlabel("tempo desde o ataque (ms)")
    eixos[0].set_ylabel("frequencia (Hz)")
    fig.colorbar(im, ax=eixos, label="dB relativo ao maximo")
    fig.savefig(pasta / "espectrograma_por_instrumento.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    # 2) envoltoria espectral media por banda
    centros = np.sqrt(BANDAS_HZ[:-1] * BANDAS_HZ[1:])
    fig, ax = plt.subplots(figsize=(8, 4))
    for c in CLASSES:
        F = np.array([g["feat"][:24] for g in golpes if g["classe"] == c])
        ax.plot(centros, F.mean(0), color=cores[c], label=c)
        ax.fill_between(centros, F.mean(0) - F.std(0), F.mean(0) + F.std(0), color=cores[c], alpha=0.2)
    ax.set_xscale("log"); ax.set_xlabel("frequencia (Hz)"); ax.set_ylabel("energia relativa (dB)")
    ax.set_title("Envoltoria espectral media por instrumento (faixa = 1 desvio)"); ax.legend(); ax.grid(alpha=0.3)
    fig.savefig(pasta / "envoltoria_espectral.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    # 3) dispersao de dois atributos
    i1, i2 = NOMES_FEAT.index("log_centroide"), NOMES_FEAT.index("inclinacao_dB_s")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for c in CLASSES:
        F = np.array([g["feat"] for g in golpes if g["classe"] == c])
        ax.scatter(10 ** F[:, i1], F[:, i2], s=14, color=cores[c], label=c, alpha=0.7)
    ax.set_xscale("log"); ax.set_xlabel("centroide espectral (Hz)"); ax.set_ylabel("inclinacao do decaimento (dB/s)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.savefig(pasta / "dispersao_atributos.png", dpi=130, bbox_inches="tight"); plt.close(fig)


def grafico_confusao(cm, titulo, caminho):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(CLASSES); ax.set_yticks(range(3)); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("previsto"); ax.set_ylabel("real"); ax.set_title(titulo)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    fig.savefig(caminho, dpi=130, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- treino e avaliacao
def candidatos():
    return {
        "centroide_mais_proximo": make_pipeline(StandardScaler(), NearestCentroid()),
        "knn_5": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "svm_rbf": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
    }


def treinar(calib, aval, saida, metodo="fluxo"):
    saida = Path(saida); saida.mkdir(parents=True, exist_ok=True)
    print("Calibracao:"); gc = carregar_conjunto(calib, metodo)
    X, y, grupos = matriz(gc)
    graficos_calibracao(gc, saida)
    # selecao do modelo: validacao cruzada AGRUPADA POR TOMADA (golpes da mesma tomada nao se separam)
    ntakes = {c: len({g["take"] for g in gc if g["classe"] == c}) for c in CLASSES}
    if min(ntakes.values()) >= 2:
        grupos_cv = grupos
        print(f"\nValidacao cruzada por tomada ({min(5, len(set(grupos)))} dobras) nos dados de calibracao:")
    else:
        # sem 2 tomadas por instrumento nao existe validacao por tomada: blocos contiguos de 8 golpes
        # da MESMA tomada. Resultado OTIMISTA (mesma sala, mesmo dia, mesmo executante).
        grupos_cv = np.array([f"{g['take']}#{g['idx'] // 8}" for g in gc])
        print(f"\nAVISO: tomadas por instrumento = {ntakes}. Validacao por blocos de 8 golpes da mesma tomada "
              "(otimista); grave mais tomadas para uma validacao real.")
    nsp = min(5, len(set(grupos_cv)))
    resultados = {}
    for nome, modelo in candidatos().items():
        pred = cross_val_predict(modelo, X, y, groups=grupos_cv, cv=GroupKFold(nsp))
        resultados[nome] = f1_score(y, pred, average="macro")
        print(f"  {nome:24s} F1 macro = {resultados[nome]:.3f}")
    melhor = max(resultados, key=resultados.get)
    print(f"-> escolhido: {melhor}")
    modelo = candidatos()[melhor].fit(X, y)
    ga = []
    if aval:
        print("\nAvaliacao (tomadas separadas):")
        ga = carregar_conjunto(aval, metodo, excluir={_hash(a) for _, a in listar_audios(calib)})
        if not ga:
            print("  (nenhum golpe util na avaliacao: etapa pulada. Ela precisa de tomadas DIFERENTES "
                  "das de calibracao, em dados/avaliacao/<instrumento>/)")
    if ga:
        Xa, ya, _ = matriz(ga)
        pa = modelo.predict(Xa)
        print(classification_report(ya, pa, labels=CLASSES, zero_division=0))
        cm = confusion_matrix(ya, pa, labels=CLASSES)
        grafico_confusao(cm, f"avaliacao: {melhor}", saida / "matriz_confusao.png")
        print("Matriz de confusao (linhas = real):\n", cm)
    joblib.dump(dict(modelo=modelo, nome=melhor, classes=CLASSES, nomes_feat=NOMES_FEAT,
                     fs=FS, nfft=NFFT, hop=HOP), saida / "modelo.joblib")
    exportar_templates(gc, saida / "templates.npz")
    print(f"\nArquivos em {saida}/: modelo.joblib, templates.npz e graficos .png")


def exportar_templates(golpes, caminho):
    """Espectro de magnitude medio (grade da STFT de 2048) por instrumento: ponto de partida da separacao."""
    dados = {}
    for c in CLASSES:
        T = []
        for g in (g for g in golpes if g["classe"] == c):
            f, _, Z = sig.stft(g["seg"], FS, nperseg=NFFT, noverlap=NFFT - HOP, boundary="zeros", padded=True)
            m = np.abs(Z).mean(axis=1)
            T.append(m / m.sum())
        dados[c] = np.mean(T, axis=0)
    np.savez(caminho, freqs=f, **dados)


# ---------------------------------------------------------------- uso do modelo
def classificar(modelo_path, audio, metodo="fluxo"):
    m = joblib.load(modelo_path)
    x = carregar_audio(audio)
    ataques = detectar_ataques(x, metodo)
    if not len(ataques):
        print("Nenhum ataque detectado; captura insuficiente para classificacao.")
        return
    golpes = recortar_golpes(x, ataques)
    X = np.array([caracteristicas(x[i0:i1]) for i0, i1 in golpes])
    pred = m["modelo"].predict(X)
    print(f"{'t (s)':>8s}  instrumento")
    for a, p in zip(ataques, pred):
        print(f"{a / FS:8.3f}  {p}")
    cores = dict(surdo="tab:red", tamborim="tab:green", caixa="tab:blue")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    t = np.arange(len(x)) / FS
    a1.plot(t, x, color="0.6", lw=0.5)
    for a, p in zip(ataques, pred):
        a1.axvline(a / FS, color=cores[p], lw=1.2)
    a1.set_ylabel("amplitude"); a1.set_title("Golpes detectados (cor = instrumento previsto: " +
                                             ", ".join(f"{k}={v[4:]}" for k, v in cores.items()) + ")")
    f, tt, S = stft_mag(x)
    a2.pcolormesh(tt, f[1:], 20 * np.log10(S[1:] + 1e-9), shading="auto", vmin=-100, vmax=-20)
    a2.set_yscale("log"); a2.set_ylim(40, 16000); a2.set_xlabel("tempo (s)"); a2.set_ylabel("Hz")
    destino = Path(audio).with_suffix(".deteccao.png")
    fig.savefig(destino, dpi=120, bbox_inches="tight"); plt.close(fig)
    print("Figura:", destino)
    print("Aviso: o modelo foi treinado com golpes isolados; em misturas ele erra. "
          "Misturas exigem a etapa de separacao.")


# ---------------------------------------------------------------- dados sinteticos (so para testar o codigo)
def _golpe_sintetico(c, rng):
    n = int(0.5 * FS); t = np.arange(n) / FS
    if c == "surdo":
        f0 = rng.uniform(55, 75)
        y = (np.sin(2 * np.pi * f0 * t) * np.exp(-t / 0.18) +
             0.4 * np.sin(2 * np.pi * 2.1 * f0 * t) * np.exp(-t / 0.08))
        y += 0.3 * rng.standard_normal(n) * np.exp(-t / 0.004)
    elif c == "tamborim":
        f0 = rng.uniform(900, 1100)
        y = sum(a * np.sin(2 * np.pi * r * f0 * t) for a, r in [(1, 1), (0.6, 1.7), (0.4, 2.6)]) * np.exp(-t / 0.025)
        y += 0.5 * rng.standard_normal(n) * np.exp(-t / 0.003)
    else:
        sos = sig.butter(4, [1500, 8000], btype="band", fs=FS, output="sos")
        y = sig.sosfilt(sos, rng.standard_normal(n)) * np.exp(-t / 0.08)
        y += 0.5 * np.sin(2 * np.pi * rng.uniform(170, 200) * t) * np.exp(-t / 0.05)
    return y / np.abs(y).max()


def gerar_dados_demo(raiz, rng):
    for conj, ntakes in [("calibracao", 6), ("avaliacao", 3)]:
        for c in CLASSES:
            pasta = Path(raiz) / conj / c; pasta.mkdir(parents=True, exist_ok=True)
            for k in range(ntakes):
                x = np.zeros(int(10 * FS))
                pos = 0.3
                while pos < 9.3:
                    y = _golpe_sintetico(c, rng) * rng.uniform(0.3, 1.0)
                    i = int(pos * FS); x[i:i + len(y)] += y[:len(x) - i]
                    pos += rng.uniform(0.25, 0.45)
                x += 0.002 * rng.standard_normal(len(x))
                sf.write(pasta / f"take_{k + 1}.wav", 0.8 * x / np.abs(x).max(), FS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="gera dados sinteticos e roda tudo (so para testar o codigo)")
    t = sub.add_parser("treinar")
    t.add_argument("--calib", required=True); t.add_argument("--aval"); t.add_argument("--saida", default="resultados")
    t.add_argument("--metodo", choices=["fluxo", "energia"], default="fluxo")
    c = sub.add_parser("classificar")
    c.add_argument("--modelo", required=True); c.add_argument("--audio", required=True)
    c.add_argument("--metodo", choices=["fluxo", "energia"], default="fluxo")
    a = ap.parse_args()
    if a.cmd == "demo":
        rng = np.random.default_rng(0)
        gerar_dados_demo("dados_demo", rng)
        treinar("dados_demo/calibracao", "dados_demo/avaliacao", "resultados_demo")
        classificar("resultados_demo/modelo.joblib", "dados_demo/avaliacao/caixa/take_1.wav")
    elif a.cmd == "treinar":
        treinar(a.calib, a.aval, a.saida, a.metodo)
    else:
        classificar(a.modelo, a.audio, a.metodo)


if __name__ == "__main__":
    main()
