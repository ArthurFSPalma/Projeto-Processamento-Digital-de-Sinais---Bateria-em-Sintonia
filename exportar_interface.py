"""Reproduz análises das gravações do grupo e exporta áudio/manifesto para a interface."""
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import soundfile as sf
import joblib
from threadpoolctl import threadpool_limits
from identificacao import FS, CLASSES, carregar_audio, listar_audios, detectar_ataques, recortar_golpes, caracteristicas
from separacao import aprender_dicionario, separar

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'interface'/'dados'
OUT.mkdir(parents=True,exist_ok=True)

def exportar():
    model=joblib.load(ROOT/'resultados_reproduzidos/modelo_local.joblib')
    try:  # preserva tipo/fonte/instrumentos dos casos reais registrados por adicionar_caso_real.py
        anteriores={m['nome']:m for m in json.loads((OUT/'manifesto.json').read_text(encoding='utf-8'))['misturas']}
    except (OSError,ValueError,KeyError):
        anteriores={}
    report={'gerado_utc':datetime.now(timezone.utc).isoformat(),'fs':FS,'solos':[],'misturas':[],
            'limites':'Classificador ajustado com as seis tomadas disponíveis. Resultados destas tomadas não são teste independente. Separação exploratória sem fontes isoladas verdadeiras.'}
    def save(name,x,gain):
        sf.write(OUT/name,x*gain,FS,subtype='FLOAT')
        return 'dados/'+name
    for i,(label,path) in enumerate(listar_audios(ROOT/'Dados/calibracao')):
        x=carregar_audio(path);idx=detectar_ataques(x,model['metodo'])
        feats=[caracteristicas(x[a:b]) for a,b in recortar_golpes(x,idx)]
        predictions=model['modelo'].predict(feats).tolist() if feats else []
        gain=min(1.,.9/max(np.max(abs(x)),1e-12))
        info=sf.info(path)
        report['solos'].append({'id':f'solo{i}','nome':path.name,'classe_informada':label,'audio':save(f'solo{i}.wav',x,gain),
             'duracao':len(x)/FS,'fs_original':info.samplerate,'sha256_original':hashlib.sha256(path.read_bytes()).hexdigest(),
             'ganho_escuta':gain,'eventos':[{'tempo':float(t/FS),'classe':c} for t,c in zip(idx,predictions)],'metodo':model['metodo'],'modelo':model['nome']})
        print('Exportado',path.name,flush=True)
    print('Aprendendo dicionário NMF para reproduzir as duas misturas...',flush=True)
    W,limits=aprender_dicionario(ROOT/'Dados/calibracao')
    for i,path in enumerate(sorted((ROOT/'Dados/avaliacao').glob('*.wav'))):
        x=carregar_audio(path);tracks=separar(x,W,limits)
        peak=max(np.max(abs(x)),*(np.max(abs(y)) for y in tracks),np.max(sum(abs(y) for y in tracks)))
        gain=min(1.,.9/max(peak,1e-12))
        item={'id':f'mix{i}','nome':path.name,'duracao':len(x)/FS,'original':save(f'mix{i}_original.wav',x,gain),'ganho_comum_escuta':gain,
              'sha256_original':hashlib.sha256(path.read_bytes()).hexdigest(),'faixas':{},'eventos':{},'parametros':{'k':8,'iteracoes':200,'fs':FS},
              'erro_relativo_reconstrucao':float(np.linalg.norm(sum(tracks)-x)/max(np.linalg.norm(x),1e-12))}
        meta=anteriores.get(path.name,{})
        item['tipo']=meta.get('tipo','controlado')
        for k in ('fonte','instrumentos','descricao'):
            if k in meta: item[k]=meta[k]
        for c,y in zip(CLASSES,tracks):
            item['faixas'][c]=save(f'mix{i}_{c}.wav',y,gain)
            item['eventos'][c]=(detectar_ataques(y,'fluxo')/FS).tolist()
        report['misturas'].append(item);print('Separada',path.name,flush=True)
    (OUT/'manifesto.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Manifesto e áudios exportados:',OUT,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):exportar()
