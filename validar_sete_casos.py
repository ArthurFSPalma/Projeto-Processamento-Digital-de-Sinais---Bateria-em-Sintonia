import json,time
from pathlib import Path
import servidor
rows=[]
for item in servidor.CATALOG['misturas']:
 job='validacao_'+item['id']+'_'+str(time.time_ns())
 servidor.JOBS[job]={'id':job,'status':'queued'}
 servidor.process(job,[item['id']],'separate')
 r=servidor.JOBS[job]
 row={'caso':item['nome'],'tipo':item.get('tipo'),'status':r['status'],'seconds':r.get('seconds'),'message':r.get('message'),'execucao':job}
 if r['status']=='done':
  out=r['result'][0];row['erro_reconstrucao']=out['erro_relativo_reconstrucao'];row['avisos']=out.get('avisos',[])
  for path in [out['original'],*out['faixas'].values()]:assert (servidor.UI/path).is_file()
 rows.append(row)
 Path('documentacao/validacao_sete_casos.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
 print(row,flush=True)
assert len(rows)==7 and all(r['status']=='done' for r in rows)
