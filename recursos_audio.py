"""Operações auditáveis de escuta e treino; não alteram o classificador."""
import io
import math
import numpy as np
import scipy.signal as signal
import soundfile as sf


def mono(raw, target=44100):
    info = sf.info(io.BytesIO(raw))
    if not .1 <= info.duration <= 60:
        raise ValueError('Use uma gravação entre 0,1 e 60 segundos.')
    x, fs = sf.read(io.BytesIO(raw), always_2d=True)
    if not np.isfinite(x).all():
        raise ValueError('O áudio contém amostras inválidas.')
    channel = int(np.argmax(np.mean(x*x, axis=0)))
    meta = {'fs_original': fs, 'canais': x.shape[1], 'canal_utilizado': channel+1,
            'duracao_original': len(x)/fs, 'pico_original': float(abs(x).max()),
            'fracao_limite': float(np.mean(abs(x[:, channel]) >= .999)) if info.subtype.startswith('PCM') else None}
    x = x[:, channel]
    if fs != target:
        divisor = math.gcd(fs, target)
        x = signal.resample_poly(x, target//divisor, fs//divisor)
    return x, meta


def wav(x, fs=44100):
    """Escala somente se necessário para evitar clipping no arquivo de escuta."""
    x = np.asarray(x, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Áudio vazio ou inválido.')
    gain = min(1., .95/max(float(np.max(abs(x))), 1e-12))
    out = io.BytesIO()
    sf.write(out, x*gain, fs, format='WAV', subtype='PCM_16')
    return out.getvalue()


def recortar(x, inicio, fim, fs=44100):
    if not 0 <= inicio < fim <= len(x)/fs + 1/fs:
        raise ValueError('Defina início e fim dentro da gravação.')
    a, b = round(inicio*fs), min(len(x), round(fim*fs))
    if b-a < round(.1*fs):
        raise ValueError('Selecione pelo menos 0,1 segundo.')
    return x[a:b].copy(), a/fs


def cliques(tempos, tamanho, fs=44100, frequencia=1600):
    out = np.zeros(tamanho)
    t = np.arange(round(.025*fs))/fs
    pulse = np.sin(2*np.pi*frequencia*t)*np.exp(-t*170)
    for time in tempos:
        start = round(float(time)*fs)
        if 0 <= start < tamanho:
            end = min(tamanho, start+len(pulse))
            out[start:end] += pulse[:end-start]
    return out


def sonificar(x, tempos, fs=44100):
    base = x / max(float(np.max(abs(x))), 1e-12)
    return .6*base + .3*cliques(tempos, len(x), fs)


def padrao(passos, bpm, subdivisao=4, fs=44100, amostra=None):
    """Grade regular, em semicolcheias por padrão; não impõe swing ao áudio real."""
    if not 40 <= bpm <= 240 or subdivisao not in (2, 3, 4):
        raise ValueError('Andamento ou subdivisão inválidos.')
    levels = {'Pausa': 0, 'Normal': .65, 'Acento': 1.}
    if not 1 <= len(passos) <= 64 or any(p not in levels for p in passos):
        raise ValueError('Grade inválida.')
    step = 60/bpm/subdivisao
    times = [i*step for i,p in enumerate(passos) if levels[p]]
    duration = len(passos)*step
    if amostra is None:
        t = np.arange(round(.16*fs))/fs
        amostra = np.sin(2*np.pi*180*t)*np.exp(-t*35)*np.minimum(t/.002, 1)
    amostra = np.asarray(amostra, dtype=float)
    amostra = amostra/max(float(np.max(abs(amostra))), 1e-12)
    out = np.zeros(round(duration*fs))
    for i,p in enumerate(passos):
        start = round(i*step*fs)
        end = min(len(out), start+len(amostra))
        out[start:end] += amostra[:end-start]*levels[p]*.7
    return out, times


def misturar(faixas, ganhos):
    if not faixas or len(faixas) != len(ganhos):
        raise ValueError('Selecione faixas e ganhos correspondentes.')
    if any(not 0 <= g <= 1 for g in ganhos):
        raise ValueError('Ganho fora do intervalo 0 a 1.')
    out = np.zeros(max(map(len, faixas)))
    for x,g in zip(faixas, ganhos):
        out[:len(x)] += x*g
    return out


def filtrar(x, low, high, fs=44100):
    if not 0 < low < high < fs/2:
        raise ValueError('Cortes inválidos para a frequência de amostragem.')
    sos = signal.butter(4, [low, high], btype='bandpass', fs=fs, output='sos')
    # Aplicação causal: fase/atraso são parte do resultado e não são ocultados.
    y = signal.sosfilt(sos, x)
    f, h = signal.sosfreqz(sos, worN=1024, fs=fs)
    return y, f, 20*np.log10(np.maximum(abs(h), 1e-8))
