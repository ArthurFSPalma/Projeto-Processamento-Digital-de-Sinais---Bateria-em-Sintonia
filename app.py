"""Interface local de treino, inspeção de sinais e evidências reproduzíveis."""
import os
import io
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import base64
import joblib
import numpy as np
import pandas as pd
import scipy.signal as sig
import streamlit as st
import streamlit.components.v1 as components
import matplotlib.pyplot as plt
from identificacao import FS, CLASSES, detectar_ataques, recortar_golpes, caracteristicas
from ritmo import compare, checked_events
from recursos_audio import mono, wav, recortar, sonificar, cliques, padrao, misturar, filtrar

ROOT = Path(__file__).resolve().parent
# Diretório alternativo permite testar persistência sem criar referências reais.
STORE = Path(os.environ.get('BATERIA_STORAGE', str(ROOT)))
REFS = STORE/'referencias_revisadas'
HISTORY = STORE/'historico'
for folder in (REFS, HISTORY):
    folder.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title='Bateria em Sintonia', layout='wide')
st.title('Bateria em Sintonia')
st.caption('Ouça, pratique e compare • surdo, caixa e tamborim')


def mostrar(fig):
    st.pyplot(fig)
    plt.close(fig)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, indent=2).encode('utf-8')


@st.cache_data(max_entries=12, show_spinner=False)
def analisar(raw, inicio, fim):
    x, meta = mono(raw, FS)
    x, offset = recortar(x, inicio, fim, FS)
    eventos = {m: (detectar_ataques(x, m)/FS).tolist() for m in ('fluxo', 'energia')}
    return x, meta, eventos, offset


@st.cache_resource
def modelo_local(modificado):
    return joblib.load(ROOT/'resultados_reproduzidos/modelo_local.joblib')


def referencias():
    refs = []
    for path in sorted(REFS.glob('*.json')):
        try:
            r = json.loads(path.read_text(encoding='utf-8'))
            r['tempos'] = checked_events(r['tempos'], 2)
            if r['instrumento'] not in CLASSES or not str(r['nome']).strip():
                raise ValueError('Referência inválida')
            r['_id'] = path.stem
            refs.append(r)
        except (ValueError, KeyError, TypeError):
            st.warning(f'Referência inválida ignorada: {path.name}')
    return refs


def salvar_ref(ref, audio):
    ref['tempos'] = checked_events(ref['tempos'], 2)
    if not ref['nome'].strip():
        raise ValueError('Informe um nome para o exercício.')
    ident = hashlib.sha256(json_bytes(ref)).hexdigest()[:16]
    (REFS/(ident+'.wav')).write_bytes(audio)
    (REFS/(ident+'.json')).write_bytes(json_bytes(ref))
    return ident


def player_velocidade(audio, repetir):
    # O navegador altera velocidade com preservesPitch; não muda o sinal analisado.
    encoded = base64.b64encode(audio).decode('ascii')
    components.html('''<style>body{font:14px Arial;color:#333}audio{width:100%}</style>
    <audio id="player" controls '''+('loop' if repetir else '')+''' src="data:audio/wav;base64,'''+encoded+'''"></audio>
    <label>Velocidade de escuta <select id="speed"><option value="0.5">0,5×</option><option value="0.75">0,75×</option><option value="1" selected>1×</option><option value="1.25">1,25×</option></select></label>
    <script>const p=document.getElementById('player');p.preservesPitch=true;
    document.getElementById('speed').onchange=e=>{p.playbackRate=Number(e.target.value);p.preservesPitch=true;};</script>''', height=105)


def grafico_comparacao(result):
    ref, obs = np.array(result['expected_relative']), np.array(result['observed_relative'])
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), constrained_layout=True)
    axes[0].vlines(ref, .85, 1.15, color='#1976b9', label='Referência')
    axes[0].vlines(obs, -.15, .15, color='#db8720', label='Execução')
    for p in result['pairs']:
        a, b = p['expected_index'], p['observed_index']
        axes[0].plot([ref[a], obs[b]], [1, 0], alpha=.3, color='green' if p['within_tolerance'] else 'red')
    axes[0].scatter(ref[result['missing']], np.ones(len(result['missing'])), marker='x', color='red', label='Ausente')
    axes[0].scatter(obs[result['extra']], np.zeros(len(result['extra'])), marker='x', color='purple', label='Extra')
    axes[0].set_yticks([0, 1], ['Execução', 'Referência'])
    axes[0].set_xlabel('Segundos após a primeira batida de cada sequência')
    axes[0].legend(loc='upper right', ncol=4)
    pairs = result['pairs']
    axes[1].axhspan(-result['tolerance_ms'], result['tolerance_ms'], alpha=.1, color='green', label='Tolerância')
    axes[1].axhline(0, color='black', lw=.7)
    axes[1].scatter([p['expected_index']+1 for p in pairs], [p['error_ms'] for p in pairs], color='#1976b9')
    axes[1].set_xlabel('Batida da referência (somente pares associados)')
    axes[1].set_ylabel('Desvio (ms)\n− adiantou / + atrasou')
    mostrar(fig)


source = st.radio('Origem do áudio', ['Gravações do grupo', 'Enviar arquivo', 'Gravar pelo microfone'], horizontal=True)
raw = None
escolha = ''
if source == 'Gravações do grupo':
    files = sorted((ROOT/'Dados/calibracao').glob('*'))
    escolha = st.selectbox('Gravação do grupo', [p.name for p in files])
    if escolha:
        raw = (ROOT/'Dados/calibracao'/escolha).read_bytes()
elif source == 'Enviar arquivo':
    uploaded = st.file_uploader('Áudio solo, até 60 segundos e 25 MB', type=['wav', 'mp3', 'flac', 'ogg'])
    if uploaded:
        raw, escolha = uploaded.getvalue(), uploaded.name
else:
    st.info('Grave um instrumento por vez, encerre a gravação e aguarde a análise. Não é avaliação ao vivo. O navegador solicitará acesso ao microfone.')
    recorded = st.audio_input('Gravar tentativa (máximo 60 segundos)', sample_rate=FS)
    if recorded:
        raw, escolha = recorded.getvalue(), 'gravacao_microfone.wav'

x = None
if raw:
    try:
        if len(raw) > 25*1024*1024:
            raise ValueError('Arquivo maior que 25 MB.')
        full, meta = mono(raw, FS)
        sha = hashlib.sha256(raw).hexdigest()
        duration = len(full)/FS
        with st.expander('Selecionar trecho do exercício', expanded=False):
            c1, c2 = st.columns(2)
            inicio = c1.number_input('Início (s)', 0., duration, 0., .01, key='inicio_'+sha)
            fim = c2.number_input('Fim (s)', 0., duration, duration, .01, key='fim_'+sha)
            st.caption('A análise usa somente o trecho escolhido. Os tempos mostrados começam no início desse trecho. Um recorte parcial não representa avaliação da rotina inteira.')
        x, meta, eventos, offset = analisar(raw, inicio, fim)
        st.caption(f'{escolha} · trecho {offset:.2f}–{offset+len(x)/FS:.2f} s · original {meta["fs_original"]} Hz · análise {FS} Hz · canal {meta["canal_utilizado"]}')
        if (meta['fracao_limite'] or 0) > .001:
            st.warning('Possível saturação na captura PCM original. Confira o áudio antes de avaliar.')
        if max(abs(x)) < 1e-7:
            st.warning('O trecho contém silêncio; não permite avaliação rítmica.')
        st.audio(wav(x), format='audio/wav')
        expected = 'tamborim' if ('tamb' in escolha.lower()) else 'caixa' if 'caixa' in escolha.lower() else 'surdo'
        c1, c2 = st.columns(2)
        instrumento = c1.selectbox('Instrumento esperado', CLASSES, index=CLASSES.index(expected), key='instrumento_'+sha)
        metodo = c2.selectbox('Método de detecção', ['fluxo', 'energia'])
        tempos = eventos[metodo]
    except (ValueError, RuntimeError) as e:
        st.error(str(e))
        x = None

treino, explorar, criar, misturas, resultados = st.tabs(['Treinar', 'Explorar áudio', 'Criar exercício', 'Faixas separadas', 'Resultados'])

with treino:
    if x is None:
        st.info('Selecione ou grave um áudio para começar.')
    else:
        st.subheader('Comparar com o exercício do mestre')
        refs = referencias()
        if not refs:
            st.info('Abra “Criar exercício” para revisar uma referência gravada ou montar um padrão em grade.')
        else:
            r = refs[st.selectbox('Referência do exercício', range(len(refs)), format_func=lambda i: refs[i]['nome']+' · '+refs[i]['instrumento'])]
            ref_audio = REFS/(r['_id']+'.wav')
            if ref_audio.exists():
                st.write('Ouvir referência')
                st.audio(ref_audio.read_bytes())
            st.caption('Origem: '+r.get('origem', 'referência gravada revisada'))
            tolerancia = st.slider('Tolerância provisória (ms)', 10, 250, 80, 5)
            st.caption('Alinhamento pela primeira batida, sem corrigir andamento. O atraso inicial não é avaliado; uma primeira batida ausente ou ruído inicial pode afetar a associação. A tolerância precisa de validação musical.')
            context = {'arquivo': escolha, 'sha256': sha, 'trecho': [offset, offset+len(x)/FS], 'metodo': metodo, 'instrumento': instrumento, 'referencia': r['_id'], 'tolerancia_ms': tolerancia}
            signature = hashlib.sha256(json_bytes(context)).hexdigest()
            if st.button('Avaliar sequência', type='primary'):
                try:
                    if instrumento != r['instrumento']:
                        raise ValueError('Escolha o instrumento correspondente à referência.')
                    if (meta['fracao_limite'] or 0) > .01 or not tempos:
                        raise ValueError('Captura insuficiente: silêncio, ausência de ataques ou possível saturação forte.')
                    result = compare(r['tempos'], tempos, tolerancia)
                    report = {'contexto': context, 'referencia_snapshot': {k:v for k,v in r.items() if k!='_id'}, 'tempos_observados': tempos, 'metadados': meta, 'resultado': result, 'data_utc': datetime.now(timezone.utc).isoformat(), 'mesma_tomada': sha == r.get('source_sha256'), 'escopo': 'Comparação de tempos; identidade do instrumento informada pelo usuário. Não avalia acentos nem misturas.'}
                    st.session_state['avaliacao_atual'] = (signature, report)
                except ValueError as e:
                    st.error(str(e))
            saved = st.session_state.get('avaliacao_atual')
            if saved and saved[0] == signature:
                report = saved[1]
                result = report['resultado']
                (st.success if result['recognized'] else st.error)('Sequência reconhecida' if result['recognized'] else 'Sequência incorreta em relação à referência')
                if report['mesma_tomada']:
                    st.warning('Mesma tomada da referência: demonstração do fluxo, não teste independente.')
                cols = st.columns(4)
                for col, name, value in zip(cols, ['Batidas no tempo', 'Ausentes', 'Extras', 'Erro médio dos pares'], [result['matched'], len(result['missing']), len(result['extra']), str(result['mean_absolute_error_ms'])+' ms']):
                    col.metric(name, value)
                grafico_comparacao(result)
                st.caption('A classificação do instrumento é exploratória e não determina esta decisão rítmica. Acentos e força das batidas não são avaliados.')
                st.dataframe(result['pairs'], hide_index=True)
                st.download_button('Baixar avaliação completa', json_bytes(report), 'avaliacao_ritmica.json', 'application/json')
                if st.button('Salvar tentativa no histórico'):
                    ident = hashlib.sha256(json_bytes(report)).hexdigest()[:20]
                    (HISTORY/(ident+'.json')).write_bytes(json_bytes(report))
                    st.success('Tentativa salva com referência, parâmetros e tempos utilizados.')

with explorar:
    if x is None:
        st.info('Selecione um áudio para explorar.')
    else:
        repetir = st.checkbox('Repetir trecho em loop')
        player_velocidade(wav(x), repetir)
        st.caption('Velocidade é apenas para escuta; preservação de altura depende do navegador. A análise usa o áudio na velocidade original.')
        st.download_button('Baixar trecho WAV', wav(x), 'trecho.wav', 'audio/wav')
        fig, ax = plt.subplots(figsize=(11, 3))
        step = max(1, len(x)//20000)
        ax.plot(np.arange(0,len(x),step)/FS, x[::step], color='#666', lw=.5)
        for method, times in eventos.items():
            ax.vlines(times, -max(abs(x)), max(abs(x)), alpha=.5, color='#1976b9' if method=='fluxo' else '#db8720', label=method)
        ax.set(xlabel='Tempo no trecho (s)', ylabel='Amplitude')
        ax.legend()
        mostrar(fig)
        st.write({f'Golpes por {m}': len(e) for m,e in eventos.items()})
        st.write('Ouvir áudio com cliques nos ataques detectados')
        marked = wav(sonificar(x, tempos))
        st.audio(marked, loop=repetir)
        st.download_button('Baixar áudio com marcações', marked, 'ataques_marcados.wav', 'audio/wav')
        st.caption('Clique sem golpe audível sugere falso positivo; golpe sem clique sugere omissão. A escuta ajuda a revisar, mas não substitui anotação independente.')
        with st.expander('Espectrograma e parâmetros de STFT'):
            nfft = st.select_slider('Janela Hann (amostras)', [512, 1024, 2048, 4096], value=2048)
            hop = nfft//8
            f,t,z = sig.stft(x, FS, window='hann', nperseg=nfft, noverlap=nfft-hop)
            db = 20*np.log10(np.maximum(abs(z), 1e-12))
            db -= np.max(db)
            fig, ax = plt.subplots(figsize=(11, 3))
            im = ax.pcolormesh(t, f, db, vmin=-80, vmax=0, shading='auto', cmap='magma')
            ax.set(ylim=(0, 16000), xlabel='Tempo no trecho (s)', ylabel='Frequência (Hz)')
            fig.colorbar(im, ax=ax, label='dB relativos ao máximo')
            mostrar(fig)
            st.caption(f'Janela: {1000*nfft/FS:.2f} ms; avanço: {1000*hop/FS:.2f} ms; espaçamento espectral: {FS/nfft:.2f} Hz. Esta escolha modifica somente a visualização, não o detector.')
        with st.expander('Inspecionar golpes e classificação'):
            modelpath = ROOT/'resultados_reproduzidos/modelo_local.joblib'
            rows = [{'tempo_trecho_s': t, 'tempo_arquivo_s': t+offset} for t in tempos]
            if tempos and modelpath.exists():
                model = modelo_local(modelpath.stat().st_mtime)['modelo']
                cuts = recortar_golpes(x, np.round(np.array(tempos)*FS).astype(int))
                predictions = model.predict(np.array([caracteristicas(x[a:b]) for a,b in cuts]))
                for row,pred in zip(rows,predictions):
                    row['instrumento_previsto'] = str(pred)
            st.dataframe(rows, hide_index=True)
            st.caption('Modelo fechado em três classes e treinado com as tomadas disponíveis; não rejeita sons desconhecidos nem demonstra identificação em misturas.')
            if tempos:
                hit = st.selectbox('Ouvir golpe detectado', range(len(tempos)), format_func=lambda i:f'{i+1}: {tempos[i]:.3f} s')
                a = max(0, round((tempos[hit]-.01)*FS))
                b = min(len(x), round((tempos[hit]+.20)*FS))
                st.audio(wav(x[a:b]))
            st.download_button('Baixar eventos CSV', pd.DataFrame(rows).to_csv(index=False).encode('utf-8'), 'eventos.csv', 'text/csv')
            st.download_button('Baixar eventos e parâmetros', json_bytes({'arquivo':escolha,'sha256':sha,'trecho_inicio_s':offset,'metadados':meta,'metodo':metodo,'eventos':tempos}), 'eventos.json', 'application/json')
        with st.expander('Laboratório de filtro passa-faixa'):
            low, high = st.slider('Faixa de passagem (Hz)', 20, 20000, (100, 8000), 20)
            if low < high:
                y,f,response = filtrar(x,low,high)
                st.audio(wav(y))
                fig,ax = plt.subplots(figsize=(10,2.5))
                ax.semilogx(f[1:],response[1:]); ax.set(xlabel='Frequência (Hz)',ylabel='Ganho (dB)',ylim=(-80,5)); ax.grid(alpha=.2)
                mostrar(fig)
                st.download_button('Baixar trecho filtrado', wav(y), 'trecho_filtrado.wav', 'audio/wav')
                st.caption('Butterworth passa-faixa, parâmetro de ordem 4 (ordem total 8), seções de segunda ordem, aplicação causal. Pode mudar fase, ataques e timbre. Este experimento não muda os eventos nem a avaliação da aba Treinar; não é separação de instrumentos.')
            else:
                st.info('O corte superior deve ser maior que o inferior.')

with criar:
    st.subheader('Biblioteca de exercícios')
    mode = st.radio('Construir referência a partir de', ['Gravação revisada', 'Grade rítmica'], horizontal=True)
    if mode == 'Gravação revisada':
        if x is None:
            st.info('Selecione a gravação correta do mestre.')
        else:
            nome = st.text_input('Nome do exercício', key='nome_gravacao')
            text = st.text_area('Tempos no trecho (segundos separados por ponto e vírgula)', value='; '.join(f'{t:.4f}' for t in tempos), key=f'tempos_{sha}_{offset}_{len(x)}_{metodo}')
            revised = st.checkbox('Revisei os tempos; representam o exercício esperado.', key=f'revisado_{sha}_{offset}_{len(x)}_{metodo}')
            if st.button('Salvar referência gravada', disabled=not revised):
                try:
                    ts = checked_events([float(v.strip()) for v in text.split(';') if v.strip()],2)
                    if ts[-1] >= len(x)/FS:
                        raise ValueError('Os tempos precisam estar dentro do trecho.')
                    salvar_ref({'nome':nome.strip(),'instrumento':instrumento,'tempos':ts,'source_sha256':sha,'trecho_inicio_s':offset,'origem':'gravação revisada pelo usuário','revisao_humana_declarada':True,'metodo_inicial':metodo},wav(x))
                    st.success('Referência salva. Selecione outra tentativa na aba Treinar.')
                except ValueError as e:
                    st.error(str(e))
    else:
        nome = st.text_input('Nome do padrão', key='nome_grade')
        instrument_grid = st.selectbox('Instrumento do padrão', CLASSES)
        c1,c2,c3 = st.columns(3)
        bpm = c1.slider('Andamento da grade (BPM)',40,240,100)
        bars = c2.selectbox('Compassos de 4 tempos',[1,2,3,4])
        division = c3.selectbox('Subdivisões por tempo',[2,3,4],index=2)
        count = bars*4*division
        grid = pd.DataFrame({'Passo':range(1,count+1),'Golpe':['Normal' if i%division==0 else 'Pausa' for i in range(count)]})
        edited = st.data_editor(grid, hide_index=True, disabled=['Passo'], column_config={'Golpe':st.column_config.SelectboxColumn(options=['Pausa','Normal','Acento'],required=True)}, key=f'grade_{bars}_{division}')
        sample = None
        if x is not None and tempos and st.checkbox('Usar um golpe do áudio selecionado como som da grade'):
            selected = st.selectbox('Golpe para amostra',range(len(tempos)),format_func=lambda i:f'{i+1}: {tempos[i]:.3f} s')
            a=max(0,round((tempos[selected]-.005)*FS)); b=min(len(x),round((tempos[selected]+.18)*FS))
            sample=x[a:b]
            st.caption('Confira se o som escolhido corresponde ao instrumento do padrão. Um recorte pode conter reverberação ou parte de outro golpe.')
        generated, grid_times = padrao(edited['Golpe'].tolist(),bpm,division,FS,sample)
        st.audio(wav(generated),loop=st.checkbox('Repetir padrão'))
        st.download_button('Baixar exercício WAV',wav(generated),'exercicio_grade.wav','audio/wav')
        st.download_button('Baixar grade CSV',edited.to_csv(index=False).encode('utf-8'),'grade.csv','text/csv')
        st.caption('Referência construída, não uma nova gravação real. Acentos afetam somente a escuta; a avaliação compara tempos. A grade regular não representa automaticamente o swing do samba.')
        approved = st.checkbox('Conferi a grade e quero usá-la como exercício.')
        if st.button('Salvar padrão como referência',disabled=not approved):
            try:
                salvar_ref({'nome':nome.strip(),'instrumento':instrument_grid,'tempos':grid_times,'source_sha256':None,'origem':'grade criada pelo usuário','revisao_humana_declarada':True,'bpm':bpm,'subdivisao':division,'grade':edited['Golpe'].tolist()},wav(generated))
                st.success('Padrão salvo na biblioteca.')
            except ValueError as e:
                st.error(str(e))
    st.caption('As referências ficam nesta máquina e podem ser exportadas para outro integrante.')
    all_refs=referencias()
    if all_refs:
        st.dataframe([{'Nome':r['nome'],'Instrumento':r['instrumento'],'Batidas':len(r['tempos']),'Origem':r.get('origem','gravada')} for r in all_refs],hide_index=True)
        st.download_button('Exportar biblioteca JSON',json_bytes([{k:v for k,v in r.items() if k!='_id'} for r in all_refs]),'biblioteca_referencias.json','application/json')

with misturas:
    st.warning('Resultados exploratórios recebidos no ZIP. Sem fontes reais isoladas e sincronizadas, não há medida objetiva de qualidade de separação.')
    choices=sorted((ROOT/'Dados/avaliacao').glob('*.wav'))
    if choices:
        path=choices[st.selectbox('Mistura',range(len(choices)),format_func=lambda i:choices[i].name)]
        st.write('Mistura original');st.audio(path.read_bytes())
        tracks=[];gains=[];names=[]
        solo=st.selectbox('Ouvir somente',['Todas']+CLASSES)
        for name in CLASSES:
            p=ROOT/'separados'/f'{path.stem}_{name}.wav'
            if p.exists():
                track,_=mono(p.read_bytes(),FS)
                gain=st.slider('Volume de '+name,0.,1.,1.,.05,key='gain_'+name)
                tracks.append(track);gains.append(gain if solo in ('Todas',name) else 0.);names.append(name)
        if tracks:
            mixed=wav(misturar(tracks,gains))
            st.write('Escuta das faixas selecionadas');st.audio(mixed)
            st.download_button('Baixar combinação WAV',mixed,'combinacao_faixas.wav','audio/wav')
            st.caption('Os ganhos preservam os níveis relativos das faixas exportadas; a cópia WAV é reduzida em conjunto se necessário para evitar corte. Vazamento entre instrumentos pode continuar audível.')
        else:
            st.info('Não há faixas separadas salvas para esta mistura. O comando de reprodução está no LEIA_ME_ENTREGA.md.')

with resultados:
    st.subheader('Tentativas salvas')
    history=[]
    for path in sorted(HISTORY.glob('*.json')):
        try:
            entry=json.loads(path.read_text(encoding='utf-8'))
            rr=entry['resultado'];cc=entry['contexto']
            history.append({'data_utc':entry['data_utc'],'arquivo':cc['arquivo'],'referencia':cc['referencia'],'metodo':cc['metodo'],'tolerancia_ms':cc['tolerancia_ms'],'reconhecida':rr['recognized'],'acertos':rr['matched'],'ausentes':len(rr['missing']),'extras':len(rr['extra']),'erro_medio_ms':rr['mean_absolute_error_ms'],'mesma_tomada':entry['mesma_tomada']})
        except (ValueError,KeyError,TypeError):
            st.warning('Registro inválido ignorado: '+path.name)
    if history:
        st.dataframe(history,hide_index=True)
        st.download_button('Baixar histórico CSV',pd.DataFrame(history).to_csv(index=False).encode('utf-8'),'historico.csv','text/csv')
        st.caption('Compare tentativas do mesmo exercício, trecho, método e tolerância. Este histórico não calcula uma taxa de acerto independente sem rótulos externos.')
    else:
        st.info('Depois de avaliar uma sequência, use “Salvar tentativa no histórico”.')
    st.subheader('Experimentos de classificação')
    p=ROOT/'resultados_reproduzidos/experimentos.json'
    if p.exists():
        report=json.loads(p.read_text(encoding='utf-8'));st.warning(report['status'])
        st.dataframe(report['inventario'],hide_index=True)
        for method,entry in report['resultados'].items():
            st.write(method)
            st.dataframe([{'modelo':n,'F1_macro_CV':v['f1_macro']} for n,v in entry['modelos'].items()],hide_index=True)
        st.download_button('Baixar protocolo e resultados',p.read_bytes(),'experimentos.json','application/json')
    st.info('Gravações realizadas pelo mestre. “Tambuca” confirmado como tamborim. Ainda faltam tempos anotados independentemente e ensaios musicais corretos/incorretos reservados para avaliação.')
