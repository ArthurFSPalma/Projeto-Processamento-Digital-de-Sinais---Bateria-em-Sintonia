"""Offline onset detection and ordered rhythm matching. No trained classifier."""
import io
import math
import wave
import numpy as np

VERSION = '0.1.0'
MAX_SECONDS = 60
MAX_EVENTS = 512


def validate_audio(samples, sample_rate):
    x = np.asarray(samples, dtype=np.float32)
    if not 8000 <= sample_rate <= 96000:
        raise ValueError('A taxa de amostragem deve ficar entre 8 e 96 kHz.')
    if x.ndim != 1 or not 0.05 * sample_rate <= x.size <= MAX_SECONDS * sample_rate:
        raise ValueError('Use um áudio entre 0,05 e 60 segundos, em um canal.')
    if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > 1.001:
        raise ValueError('O áudio contém amostras inválidas ou fora da escala.')
    return x


def read_wav(raw):
    """Read integer PCM without resampling. WAV float uses browser fallback."""
    with wave.open(io.BytesIO(raw), 'rb') as f:
        fs, channels, width, frames = f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getnframes()
        if channels not in (1, 2) or frames > fs * MAX_SECONDS:
            raise ValueError('Use um arquivo mono ou estéreo de até 60 segundos.')
        data = f.readframes(frames)
    if width == 1:
        x = (np.frombuffer(data, np.uint8).astype(np.float32) - 128) / 128
    elif width in (2, 4):
        x = np.frombuffer(data, dtype='<i2' if width == 2 else '<i4').astype(np.float64) / (2 ** (width * 8 - 1))
    elif width == 3:
        b = np.frombuffer(data, np.uint8).reshape(-1, 3).astype(np.int32)
        n = b[:, 0] | b[:, 1] << 8 | b[:, 2] << 16
        x = ((n ^ 0x800000) - 0x800000) / 8388608
    else:
        raise ValueError('Formato WAV não suportado. Use PCM de 16 ou 24 bits.')
    if len(x) != frames * channels:
        raise ValueError('O arquivo WAV está incompleto.')
    x = x.reshape(-1, channels)
    # Select the strongest channel rather than cancelling opposite-phase stereo.
    channel = int(np.argmax(np.mean(x * x, axis=0)))
    mono = validate_audio(x[:, channel], fs)
    return mono, fs, {'source_channels': channels, 'selected_channel': channel + 1,
                      'sample_rate_origin': 'original_wav', 'pcm_bits': width * 8}


def encode_wav(x, fs):
    out = io.BytesIO()
    with wave.open(out, 'wb') as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(fs)
        f.writeframes((np.clip(x, -1, 1) * 32767).astype('<i2').tobytes())
    return out.getvalue()


def detect(x, fs, method, threshold_ratio, gap_ms):
    n = int(2 ** round(math.log2(fs * 2048 / 44100)))
    hop = max(32, int(round(fs * 256 / 44100)))
    padded = np.pad(x, (n // 2, n // 2))
    frame_view = np.lib.stride_tricks.sliding_window_view(padded, n)[::hop]
    novelty = np.zeros(len(frame_view))
    previous = None
    # Batch FFT to bound memory for long recordings.
    for start in range(0, len(frame_view), 128):
        frames = frame_view[start:start + 128]
        if method == 'flux':
            feature = np.abs(np.fft.rfft(frames * np.hanning(n), axis=1))
            before = np.vstack([np.zeros(feature.shape[1]) if previous is None else previous, feature[:-1]])
            values = np.maximum(feature - before, 0).sum(axis=1)
        else:
            feature = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
            before = np.r_[0 if previous is None else previous, feature[:-1]]
            values = np.maximum(feature - before, 0)
        novelty[start:start + len(values)] = values
        previous = feature[-1]
    novelty = np.convolve(novelty, np.ones(3) / 3, mode='same')
    maximum = float(novelty.max())
    if maximum > 1e-12:
        novelty /= maximum
    median = float(np.median(novelty))
    threshold = max(threshold_ratio, median + 3 * float(np.median(np.abs(novelty - median))))
    candidates = np.flatnonzero((novelty >= threshold) &
                               (novelty >= np.r_[-1, novelty[:-1]]) &
                               (novelty > np.r_[novelty[1:], -1]))
    chosen = []
    for i in sorted(candidates, key=lambda idx: -novelty[idx]):
        if all(abs(int(i) - old) * hop / fs >= gap_ms / 1000 for old in chosen):
            chosen.append(int(i))
        if len(chosen) > MAX_EVENTS:
            raise ValueError('Muitos eventos. Use um trecho menor ou aumente o limiar de detecção.')
    events = [round(i * hop / fs, 5) for i in sorted(chosen) if i * hop < len(x)]
    if np.max(np.abs(x)) < 1e-5:
        events = []
    stride = max(1, math.ceil(len(novelty) / 900))
    return {'events': events, 'threshold': threshold, 'window': n, 'hop': hop,
            'curve': [[round(i * hop / fs, 4), round(float(novelty[i]), 5)] for i in range(0, len(novelty), stride)]}


def analyze(x, fs, threshold_ratio=0.16, gap_ms=90):
    x = validate_audio(x, fs)
    if not math.isfinite(threshold_ratio) or not 0.02 <= threshold_ratio <= 0.8:
        raise ValueError('Limiar inválido.')
    if not math.isfinite(gap_ms) or not 30 <= gap_ms <= 500:
        raise ValueError('Separação mínima inválida.')
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    clipped = float(np.mean(np.abs(x) >= 0.999))
    warnings = []
    quality = 'ok'
    if peak < 1e-5:
        quality = 'silence'; warnings.append('Não há sinal audível suficiente para avaliar o ritmo.')
    elif rms < 0.003:
        warnings.append('Gravação com nível baixo. Confira o áudio antes de interpretar os eventos.')
    if clipped > 0.001:
        warnings.append('Há amostras próximas do limite de amplitude; confira possível saturação.')
    if clipped > 0.01:
        quality = 'clipped'
    signal = x - float(np.mean(x))
    detectors = {method: detect(signal, fs, method, threshold_ratio, gap_ms) for method in ('flux', 'energy')}
    step = max(1, math.ceil(len(x) / 1100))
    envelope = [[round(i / fs, 4), round(float(np.min(x[i:i+step])), 5),
                 round(float(np.max(x[i:i+step])), 5)] for i in range(0, len(x), step)]
    return {'version': VERSION, 'duration': round(len(x)/fs, 5), 'sample_rate': fs,
            'samples': len(x), 'peak': peak, 'rms': rms, 'clipped_fraction': clipped,
            'quality': quality, 'warnings': warnings, 'waveform': envelope, 'detectors': detectors,
            'parameters': {'threshold_ratio': threshold_ratio, 'gap_ms': gap_ms,
                           'preprocessing': 'remoção da média; sem normalização de amplitude'},
            'instrument_identified': False}


def checked_events(values, minimum=0):
    if not isinstance(values, list) or not minimum <= len(values) <= MAX_EVENTS:
        raise ValueError(f'Use de {minimum} a {MAX_EVENTS} eventos.')
    result = [float(v) for v in values]
    if any(not math.isfinite(v) or v < 0 or v > MAX_SECONDS for v in result):
        raise ValueError('Os tempos precisam ser números entre 0 e 60 segundos.')
    if any(b <= a for a, b in zip(result, result[1:])):
        raise ValueError('Os tempos precisam estar em ordem crescente, sem repetições.')
    return result


def compare(expected, observed, tolerance_ms=80):
    """Monotone edit alignment. Align first hits; do not normalize tempo."""
    expected, observed = checked_events(expected, 2), checked_events(observed)
    if not math.isfinite(tolerance_ms) or not 10 <= tolerance_ms <= 250:
        raise ValueError('A tolerância precisa ficar entre 10 e 250 ms.')
    ref = np.array(expected) - expected[0]
    obs = np.array(observed) - observed[0] if observed else np.array([])
    n, m = len(ref), len(obs)
    tol = tolerance_ms / 1000
    cost = np.zeros((n+1, m+1)); moves = np.zeros((n+1, m+1), dtype=np.uint8)
    cost[:, 0] = np.arange(n+1); cost[0, :] = np.arange(m+1)
    moves[1:, 0] = 1; moves[0, 1:] = 2
    for i in range(1, n+1):
        for j in range(1, m+1):
            error = abs(ref[i-1] - obs[j-1])
            match = cost[i-1, j-1] + error / tol if error <= 1.5 * tol else float('inf')
            choices = [match, cost[i-1, j] + 1, cost[i, j-1] + 1]
            move = int(np.argmin(choices)); cost[i, j] = choices[move]; moves[i, j] = move
    i, j = n, m
    pairs, missing, extra = [], [], []
    while i or j:
        move = moves[i, j]
        if i and j and move == 0:
            error = float((obs[j-1] - ref[i-1]) * 1000)
            pairs.append({'expected_index': i-1, 'observed_index': j-1, 'error_ms': round(error, 2),
                          'within_tolerance': abs(error) <= tolerance_ms + 1e-6})
            i -= 1; j -= 1
        elif i and (not j or move == 1):
            missing.append(i-1); i -= 1
        else:
            extra.append(j-1); j -= 1
    pairs.reverse(); missing.reverse(); extra.reverse()
    correct = sum(p['within_tolerance'] for p in pairs)
    return {'recognized': correct == n == m, 'expected_count': n, 'observed_count': m,
            'matched': correct, 'missing': missing, 'extra': extra, 'pairs': pairs,
            'coverage_percent': round(100 * correct / n, 1),
            'mean_absolute_error_ms': round(float(np.mean([abs(p['error_ms']) for p in pairs])), 2) if pairs else None,
            'tolerance_ms': tolerance_ms, 'alignment': 'first_onset', 'tempo_normalized': False,
            'expected_relative': ref.tolist(), 'observed_relative': obs.tolist()}


DEMO_EVENTS = [0.5, 1.0, 1.5, 2.0, 2.75, 3.0, 3.5, 4.0]


def demo_audio(variant='reference'):
    fs = 44100
    x = np.zeros(fs * 5, np.float32)
    events = DEMO_EVENTS if variant != 'mistakes' else [0.5, 1.0, 1.5, 2.12, 3.0, 3.25, 3.5, 4.0]
    rng = np.random.default_rng(21)
    t = np.arange(int(fs * .18)) / fs
    hit = (np.sin(2*np.pi*140*t) + .22*rng.normal(size=len(t))) * np.exp(-t*32) * np.minimum(t/.002, 1)
    hit = hit / np.max(np.abs(hit)) * .65
    for event in events:
        start = int(fs*event); x[start:start+len(hit)] += hit
    return x, fs
