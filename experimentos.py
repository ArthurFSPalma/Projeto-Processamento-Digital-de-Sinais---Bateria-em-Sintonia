"""Resultados reproduziveis; CV de desenvolvimento, nao teste independente."""
import json
import hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
import joblib
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from identificacao import listar_audios, carregar_audio, detectar_ataques, recortar_golpes, caracteristicas, candidatos, CLASSES, FS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'resultados_reproduzidos'

def executar():
    OUT.mkdir(exist_ok=True)
    inventario=[]; resultados={}; datasets={}
    for metodo in ['fluxo','energia']:
        features=[]; labels=[]; groups=[]; eventos=[]
        for classe,path in listar_audios(ROOT/'Dados/calibracao'):
            x=carregar_audio(path); attacks=detectar_ataques(x,metodo)
            eventos.append({'arquivo':path.name,'classe':classe,'eventos':(attacks/FS).tolist()})
            for a,b in recortar_golpes(x,attacks):
                features.append(caracteristicas(x[a:b]));labels.append(classe);groups.append(path.name)
            if metodo=='fluxo':
                info=sf.info(path)
                inventario.append({'arquivo':path.name,'classe_por_nome':classe,'fs_original':info.samplerate,'canais':info.channels,'duracao':info.duration,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'pico':float(np.max(abs(x))),'golpes_fluxo':len(attacks),'rotulo_a_confirmar': False, 'origem_informada': 'Gravado pelo mestre da bateria; tambuca confirmado como tamborim pelo grupo'})
        X,y,g=np.asarray(features),np.asarray(labels),np.asarray(groups)
        folds=list(StratifiedGroupKFold(2,shuffle=True,random_state=42).split(X,y,g))
        for train,test in folds:
            if set(y[train])!=set(CLASSES) or set(y[test])!=set(CLASSES):
                raise ValueError('Dobras sem cobertura de todas as classes; nao reportar CV invalida.')
            assert not set(g[train]) & set(g[test])
        scores={}
        for nome,model in candidatos().items():
            pred=cross_val_predict(model,X,y,cv=folds)
            scores[nome]={'f1_macro':float(f1_score(y,pred,average='macro')),'matriz_confusao':confusion_matrix(y,pred,labels=CLASSES).tolist(),'relatorio':classification_report(y,pred,labels=CLASSES,output_dict=True,zero_division=0)}
        resultados[metodo]={'modelos':scores,'eventos':eventos,'dobras':[{'treino':sorted(set(g[a])),'validacao':sorted(set(g[b]))} for a,b in folds]}
        datasets[metodo]=(X,y)
        print(metodo,{k:round(v['f1_macro'],3) for k,v in scores.items()},flush=True)
    best_method,best_model=max(((m,n) for m in resultados for n in resultados[m]['modelos']),key=lambda pair:resultados[pair[0]]['modelos'][pair[1]]['f1_macro'])
    X,y=datasets[best_method]
    model=candidatos()[best_model].fit(X,y)
    joblib.dump({'modelo':model,'metodo':best_method,'nome':best_model,'classes':CLASSES},OUT/'modelo_local.joblib')
    report={'inventario':inventario,'classes':CLASSES,'resultados':resultados,'selecionado':{'metodo':best_method,'modelo':best_model},'status':'Validacao cruzada de desenvolvimento com duas tomadas por classe. Sem conjunto final independente rotulado. Metricas condicionadas aos golpes detectados; nao medem revocacao do detector.','referencia_ataques_humana':False}
    (OUT/'experimentos.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(OUT/'experimentos.json',flush=True)
    return report

if __name__=='__main__': executar()
