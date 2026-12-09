"""Servidor local: arquivos conhecidos -> processamento Python -> resultado da execução."""
import json
import time
import uuid
import threading
import warnings
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
UI = ROOT / 'interface'
RUNS = UI / 'execucoes'
CATALOG = json.loads((UI / 'dados/manifesto.json').read_text(encoding='utf-8'))
FILES = {}
for group, folder in [('solos', 'calibracao'), ('misturas', 'avaliacao')]:
    for item in CATALOG[group]:
        FILES[item['id']] = (group, item, ROOT / 'Dados' / folder / item['nome'])
JOBS = {}
LOCK = threading.Lock()
POOL = ThreadPoolExecutor(max_workers=1)
MODEL = None
DICTIONARY = None
DICTIONARY_WARNINGS = []

def catalog():
    return {group: [{k: v for k, v in item.items() if k in ('id', 'nome', 'classe_informada', 'duracao', 'tipo', 'fonte', 'instrumentos', 'descricao', 'inicio_trecho', 'fim_trecho', 'video_original', 'autor_exibido')} for item in CATALOG[group]] for group in ('solos', 'misturas')}

def update(job, **values):
    with LOCK:
        JOBS[job].update(values)

def process(job, ids, action):
    global MODEL, DICTIONARY, DICTIONARY_WARNINGS
    start = time.perf_counter()
    try:
        update(job, status='running', message='Carregando bibliotecas de processamento…')
        import numpy as np
        import soundfile as sf
        from threadpoolctl import threadpool_limits
        from identificacao import FS, CLASSES, carregar_audio, listar_audios, detectar_ataques, recortar_golpes, caracteristicas, candidatos
        from separacao import aprender_dicionario, separar
        import hashlib
        with threadpool_limits(limits=1):
            if action != 'separate' and MODEL is None:
                update(job, message='Preparando classificador com as gravações de calibração…')
                features, labels = [], []
                for label, path in listar_audios(ROOT / 'Dados/calibracao'):
                    x = carregar_audio(path)
                    for a, b in recortar_golpes(x, detectar_ataques(x, 'fluxo')):
                        features.append(caracteristicas(x[a:b])); labels.append(label)
                MODEL = candidatos()['centroide_mais_proximo'].fit(features, labels)
            if action == 'separate' and DICTIONARY is None:
                update(job, message='Aprendendo padrões NMF dos instrumentos. A primeira separação pode demorar…')
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter('always')
                    DICTIONARY = aprender_dicionario(ROOT / 'Dados/calibracao')
                DICTIONARY_WARNINGS = list(dict.fromkeys(str(w.message) for w in captured))
            output = RUNS / job
            output.mkdir(parents=True, exist_ok=True)
            result = []
            for ident in dict.fromkeys(ids):
                group, item, path = FILES[ident]
                update(job, message='Processando agora: ' + item['nome'])
                x = carregar_audio(path)
                out = dict(item)
                out['duracao'] = len(x) / FS
                out['execucao'] = job
                out['sha256_original'] = hashlib.sha256(path.read_bytes()).hexdigest()
                def save(suffix, y, gain):
                    filename = ident + '_' + suffix + '.wav'
                    sf.write(output / filename, y * gain, FS, subtype='FLOAT')
                    return 'execucoes/' + job + '/' + filename
                if action == 'separate':
                    tracks = separar(x, *DICTIONARY)
                    peak = max(np.max(abs(x)), np.max(sum(abs(y) for y in tracks)))
                    gain = min(1., .9 / max(peak, 1e-12))
                    out['original'] = save('original', x, gain)
                    out['ganho_comum_escuta'] = gain
                    out['faixas'], out['eventos'] = {}, {}
                    for c, y in zip(CLASSES, tracks):
                        out['faixas'][c] = save(c, y, gain)
                        out['eventos'][c] = (detectar_ataques(y, 'fluxo') / FS).tolist()
                    out['avisos'] = DICTIONARY_WARNINGS
                    out['erro_relativo_reconstrucao'] = float(np.linalg.norm(sum(tracks)-x) / max(np.linalg.norm(x), 1e-12))
                else:
                    attacks = detectar_ataques(x, 'fluxo')
                    features = [caracteristicas(x[a:b]) for a,b in recortar_golpes(x, attacks)]
                    predictions = MODEL.predict(features).tolist() if features else []
                    gain = min(1., .9 / max(np.max(abs(x)), 1e-12))
                    out['audio'] = save('original', x, gain)
                    out['ganho_escuta'] = gain
                    out['eventos'] = [{'tempo': float(t / FS), 'classe': c} for t,c in zip(attacks, predictions)]
                    out['metodo'] = 'fluxo'; out['modelo'] = 'centroide_mais_proximo'
                result.append(out)
            report = {'id': job, 'action': action, 'result': result, 'seconds': round(time.perf_counter()-start, 2), 'created_utc': __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(), 'message': 'Processamento concluído nesta execução.', 'status': 'done'}
            (output / 'resultado.json').write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding='utf-8')
            update(job, **report)
    except Exception as exc:
        update(job, status='error', message='Falha no processamento: ' + str(exc))

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(UI), **kwargs)

    def response(self, code, data):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_response(code); self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store'); self.send_header('Content-Length', str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/api/catalog':
            return self.response(200, catalog())
        if path.startswith('/api/jobs/'):
            with LOCK:
                job = dict(JOBS.get(path.rsplit('/', 1)[-1], {}))
            return self.response(200 if job else 404, job or {'message': 'Execução não encontrada.'})
        if path.startswith('/api/'):
            return self.response(404, {'message': 'Rota não encontrada.'})
        return super().do_GET()

    def do_POST(self):
        if self.path != '/api/analyze':
            return self.response(404, {'message': 'Rota não encontrada.'})
        # Only same-origin JSON requests; no cross-site or arbitrary filesystem input.
        origin = self.headers.get('Origin')
        if origin and origin != 'http://' + self.headers.get('Host', ''):
            return self.response(403, {'message': 'Origem não permitida.'})
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 4096 or self.headers.get_content_type() != 'application/json':
                raise ValueError('Requisição JSON inválida.')
            payload = json.loads(self.rfile.read(size))
            action, ids = payload.get('action'), payload.get('ids')
            if action not in ('identify', 'separate', 'compare') or not isinstance(ids, list) or len(ids) != (2 if action == 'compare' else 1):
                raise ValueError('Seleção inválida.')
            expected = 'misturas' if action == 'separate' else 'solos'
            if any(not isinstance(i, str) or i not in FILES or FILES[i][0] != expected for i in ids):
                raise ValueError('Gravação não disponível para esta função.')
        except (ValueError, TypeError, AttributeError) as exc:
            return self.response(400, {'message': str(exc)})
        with LOCK:
            if any(j['status'] in ('queued', 'running') for j in JOBS.values()):
                return self.response(409, {'message': 'Já existe um processamento em andamento. Aguarde.'})
            job = uuid.uuid4().hex
            JOBS[job] = {'id': job, 'status': 'queued', 'message': 'Preparando processamento…'}
        POOL.submit(process, job, ids, action)
        self.response(202, {'id': job})

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8768)
    args = parser.parse_args()
    print(f'Abra http://localhost:{args.port} — processamento Python local', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
