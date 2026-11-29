"""Bateria em Sintonia | etapa de SEPARACAO de misturas (surdo, tamborim, caixa).

Entrada : uma ou mais misturas (ex.: surdo + tamborim + caixa tocando samba).
Saida   : para cada mistura, 3 arquivos .wav (um por instrumento) + uma figura.

Metodo (NMF supervisionada com mascaras de Wiener):
 1. Dicionario: para cada instrumento, fatora-se o espectrograma de magnitude das gravacoes
    de calibracao (um instrumento por vez) em K padroes espectrais (NMF, divergencia KL).
 2. Na mistura, os padroes ficam FIXOS e estima-se so a ativacao de cada um ao longo do tempo
    (atualizacoes multiplicativas, KL).
 3. A contribuicao de cada instrumento em cada ponto tempo-frequencia vira uma mascara suave
    (razao de potencias). As mascaras somam 1, entao as 3 faixas somam de volta a mistura.
 4. Mascara x STFT complexa da mistura -> STFT inversa -> .wav.
Usa a mesma grade do identificacao.py (fs 44,1 kHz, janela 2048, avanco 256).

Uso:
    python separacao.py --calib dados/calibracao --mix "dados/avaliacao/samba mix.wav" --saida separados
    python separacao.py --calib dados/calibracao --mix dados/avaliacao --saida separados
(--mix aceita arquivos e/ou pastas; --k muda o numero de padroes por instrumento)
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import scipy.signal as sig
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from identificacao import CLASSES, EXTENSOES, FS, HOP, NFFT, carregar_audio, listar_audios

EPS = 1e-10


def stft_complexa(x):
    _, _, Z = sig.stft(x, FS, window="hann", nperseg=NFFT, noverlap=NFFT - HOP,
                       boundary="zeros", padded=True)
    return Z


def stft_inversa(Z, n):
    _, y = sig.istft(Z, FS, window="hann", nperseg=NFFT, noverlap=NFFT - HOP)
    out = np.zeros(n)
    m = min(n, len(y))
    out[:m] = y[:m]
    return out


# ---------------------------------------------------------------- dicionario
def aprender_dicionario(calib, k=8, limiar_dB=-45.0, max_frames=6000, seed=0):
    """Retorna (W, limites): W tem uma coluna por padrao espectral, normalizada (soma 1);
    limites[i] = (ini, fim) das colunas de CLASSES[i]."""
    from sklearn.decomposition import NMF
    rng = np.random.default_rng(seed)
    quadros = {c: [] for c in CLASSES}
    for c, arq in listar_audios(calib):
        x = carregar_audio(arq)
        V = np.abs(stft_complexa(x))
        V = V / (V.max() + EPS)                       # cada arquivo na mesma escala
        e = 10 * np.log10((V ** 2).sum(axis=0) + EPS)
        quadros[c].append(V[:, e >= e.max() + limiar_dB])   # so quadros com som (descarta silencio)
    blocos, limites, ini = [], [], 0
    for c in CLASSES:
        if not quadros[c]:
            raise SystemExit(f"ERRO: nenhuma gravacao de calibracao para '{c}' em {calib}")
        V = np.concatenate(quadros[c], axis=1)
        if V.shape[1] > max_frames:
            V = V[:, np.sort(rng.choice(V.shape[1], max_frames, replace=False))]
        ke = max(1, min(k, V.shape[1]))
        nmf = NMF(n_components=ke, init="nndsvda", solver="mu", beta_loss="kullback-leibler",
                  max_iter=300, random_state=seed)
        nmf.fit(V.T + EPS)
        W = nmf.components_.T
        W = W / (W.sum(axis=0, keepdims=True) + EPS)
        blocos.append(W)
        limites.append((ini, ini + ke))
        ini += ke
        print(f"  dicionario {c}: {ke} padroes a partir de {V.shape[1]} quadros")
    return np.concatenate(blocos, axis=1), limites


# ---------------------------------------------------------------- separacao
def estimar_ativacoes(V, W, n_iter=200, seed=0):
    """Mantem W fixo e ajusta H >= 0 minimizando a divergencia KL entre V e W@H."""
    rng = np.random.default_rng(seed)
    H = rng.random((W.shape[1], V.shape[1])) + 0.1
    norm = W.sum(axis=0)[:, None] + EPS
    for _ in range(n_iter):
        R = W @ H + EPS
        H *= (W.T @ (V / R)) / norm
    return H


def separar(x, W, limites, n_iter=200):
    Z = stft_complexa(x)
    V = np.abs(Z)
    H = estimar_ativacoes(V, W, n_iter)
    potencias = [(W[:, a:b] @ H[a:b]) ** 2 for a, b in limites]
    total = sum(potencias) + EPS
    return [stft_inversa(Z * (p / total), len(x)) for p in potencias]


def separar_arquivo(arq, W, limites, saida, n_iter=200):
    arq = Path(arq)
    x = carregar_audio(arq)
    faixas = separar(x, W, limites, n_iter)
    escala = 0.9 / max(np.abs(x).max(), EPS)          # mesma escala nas 3 faixas: preserva os niveis relativos
    print(f"\n{arq.name}  ({len(x) / FS:.1f} s)")
    for c, y in zip(CLASSES, faixas):
        destino = saida / f"{arq.stem}_{c}.wav"
        sf.write(str(destino), np.clip(y * escala, -1, 1), FS)
        pct = 10 * np.log10((y ** 2).sum() / ((x ** 2).sum() + EPS) + EPS)
        print(f"  {destino.name:40s} energia = {pct:6.1f} dB da mistura")
    cores = dict(surdo="tab:red", tamborim="tab:green", caixa="tab:blue")
    fig, eixos = plt.subplots(4, 1, figsize=(12, 7), sharex=True, sharey=True)
    t = np.arange(len(x)) / FS
    eixos[0].plot(t, x, color="0.4", lw=0.4); eixos[0].set_ylabel("mistura")
    for ax, c, y in zip(eixos[1:], CLASSES, faixas):
        ax.plot(t, y, color=cores[c], lw=0.4); ax.set_ylabel(c)
    eixos[-1].set_xlabel("tempo (s)")
    fig.suptitle(f"Separacao de {arq.name}")
    fig.savefig(saida / f"{arq.stem}_separacao.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def listar_misturas(entradas):
    arquivos = []
    for e in entradas:
        e = Path(e)
        if e.is_dir():
            arquivos += [a for a in sorted(e.iterdir()) if a.is_file() and a.suffix.lower() in EXTENSOES]
        elif e.is_file():
            arquivos.append(e)
        else:
            print(f"  AVISO: {e} nao existe")
    return arquivos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", required=True, help="pasta de calibracao (mesma do identificacao.py)")
    ap.add_argument("--mix", required=True, nargs="+", help="arquivo(s) e/ou pasta(s) com misturas")
    ap.add_argument("--saida", default="separados")
    ap.add_argument("--k", type=int, default=8, help="padroes espectrais por instrumento")
    ap.add_argument("--iter", type=int, default=200, help="iteracoes da estimativa de ativacoes")
    a = ap.parse_args()
    misturas = listar_misturas(a.mix)
    if not misturas:
        raise SystemExit("ERRO: nenhuma mistura encontrada")
    saida = Path(a.saida); saida.mkdir(parents=True, exist_ok=True)
    print("Aprendendo dicionario:")
    W, limites = aprender_dicionario(a.calib, a.k)
    for m in misturas:
        separar_arquivo(m, W, limites, saida, a.iter)
    print(f"\nArquivos em {saida}/")


if __name__ == "__main__":
    main()