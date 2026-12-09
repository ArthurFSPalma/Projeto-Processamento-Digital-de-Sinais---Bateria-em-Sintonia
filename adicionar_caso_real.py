"""Adiciona um caso real (áudio extraído de um vídeo da internet) às misturas da interface.

Uso:
    python adicionar_caso_real.py VIDEO_OU_AUDIO --nome "real1 tamborim e surdo" \
        --fonte "https://..." --instrumentos surdo tamborim [--inicio 10 --fim 40]

O que faz:
1. Usa o ffmpeg para extrair o áudio (mono, 44,1 kHz, WAV 16 bits), opcionalmente
   só o trecho entre --inicio e --fim (em segundos).
2. Salva em Dados/avaliacao/<nome>.wav.
3. Registra a gravação em interface/dados/manifesto.json como mistura do tipo "real",
   com a fonte e os instrumentos informados. A separação NMF é feita pelo servidor
   quando se clica em "Separar instrumentos no Python" na interface.

Requer o ffmpeg instalado e no PATH (https://ffmpeg.org/download.html).
"""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AVALIACAO = ROOT / 'Dados' / 'avaliacao'
MANIFESTO = ROOT / 'interface' / 'dados' / 'manifesto.json'
INSTRUMENTOS = ('surdo', 'caixa', 'tamborim')
DURACAO_MAXIMA = 60.0


def extrair(origem, destino, inicio=None, fim=None):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise SystemExit('ffmpeg não encontrado. Instale o ffmpeg e tente de novo.')
    cmd = [ffmpeg, '-y', '-hide_banner', '-loglevel', 'error']
    if inicio is not None:
        cmd += ['-ss', str(inicio)]
    cmd += ['-i', str(origem)]
    if fim is not None:
        cmd += ['-t', str(fim - (inicio or 0))]
    cmd += ['-vn', '-ac', '1', '-ar', '44100', '-c:a', 'pcm_s16le', str(destino)]
    subprocess.run(cmd, check=True)


def duracao(caminho):
    import soundfile as sf
    return round(sf.info(str(caminho)).duration, 2)


def registrar(caminho, fonte, instrumentos, descricao):
    manifesto = json.loads(MANIFESTO.read_text(encoding='utf-8'))
    misturas = manifesto['misturas']
    for item in misturas:  # gravações antigas sem tipo são os exemplos controlados do grupo
        item.setdefault('tipo', 'controlado')
    misturas[:] = [m for m in misturas if m['nome'] != caminho.name]
    usados = {m['id'] for m in misturas}
    n = 0
    while f'mix{n}' in usados:
        n += 1
    item = {
        'id': f'mix{n}',
        'nome': caminho.name,
        'tipo': 'real',
        'fonte': fonte,
        'instrumentos': instrumentos,
        'descricao': descricao,
        'duracao': duracao(caminho),
        'sha256_original': hashlib.sha256(caminho.read_bytes()).hexdigest(),
    }
    misturas.append(item)
    MANIFESTO.write_text(json.dumps(manifesto, ensure_ascii=False, indent=2), encoding='utf-8')
    return item


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('origem', help='arquivo de vídeo ou áudio (mp4, mkv, webm, mp3, wav...)')
    p.add_argument('--nome', required=True, help='nome da gravação, sem extensão')
    p.add_argument('--fonte', default='', help='link do vídeo original (para citar no artigo)')
    p.add_argument('--instrumentos', nargs='+', choices=INSTRUMENTOS, default=list(INSTRUMENTOS),
                   help='instrumentos que aparecem no vídeo')
    p.add_argument('--descricao', default='', help='observação curta sobre o vídeo')
    p.add_argument('--inicio', type=float, help='início do trecho, em segundos')
    p.add_argument('--fim', type=float, help='fim do trecho, em segundos')
    a = p.parse_args()

    origem = Path(a.origem)
    if not origem.is_file():
        raise SystemExit(f'Arquivo não encontrado: {origem}')
    nome = ''.join(ch for ch in a.nome if ch not in '<>:"/\\|?*').strip()
    if not nome:
        raise SystemExit('Nome inválido.')
    AVALIACAO.mkdir(parents=True, exist_ok=True)
    destino = AVALIACAO / (nome + '.wav')
    if destino.exists():
        raise SystemExit('Destino já existe. Use outro nome para preservar a gravação.')
    if any(v is not None and (not math.isfinite(v) or v < 0) for v in (a.inicio,a.fim)) or (a.fim is not None and a.fim <= (a.inicio or 0)):
        raise SystemExit('Intervalo inválido.')
    extrair(origem, destino, a.inicio, a.fim)
    d = duracao(destino)
    if d > DURACAO_MAXIMA:
        print(f'Aviso: {d:.1f} s. A separação pode demorar; use --inicio/--fim para um trecho de até '
              f'{DURACAO_MAXIMA:.0f} s.')
    item = registrar(destino, a.fonte, a.instrumentos, a.descricao)
    print(f'Adicionado {item["id"]}: {destino.relative_to(ROOT)} ({d:.1f} s). Reinicie o servidor.')


if __name__ == '__main__':
    main()
