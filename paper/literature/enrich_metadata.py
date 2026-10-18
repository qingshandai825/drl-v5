from pathlib import Path
import json, sys, urllib.request, urllib.parse
sys.path.insert(0, r'C:\Users\ShiyuanBai\.codex\skills\citation-management\scripts')
from _common import parse_bibtex, render_entry, protect_title
root=Path('paper/literature')
data=json.loads((root/'metadata_sources.json').read_text(encoding='utf-8-sig'))
entries=parse_bibtex((root/'references_raw.bib').read_text(encoding='utf-8-sig'))
bykey={e['key']:e for e in entries}
changes=[]
for key in ('Shen2019nexus','Crankshaw2020inferline'):
    rec=next(r for r in data['records'] if r['key']==key)
    subtitle=rec['raw'].get('subtitle',[])
    if subtitle:
        old=bykey[key]['fields']['title']
        title=old+': '+subtitle[0]
        bykey[key]['fields']['title']=protect_title(title)
        changes.append({'key':key,'field':'title','before':old,'after':title,'basis':rec['source']+' (title + subtitle)'})
e=bykey['Schulman2016high']
old=e['fields']['author']
e['fields']['author']=old.replace('Jordan, Michael and','Jordan, Michael I. and')
if old != e['fields']['author']:
    changes.append({'key':e['key'],'field':'author','before':old,'after':e['fields']['author'],'basis':'https://arxiv.org/pdf/1506.02438 title page'})
book=bykey['Neely2010stochastic']
book['fields']['series']=book['fields'].pop('journal')
changes.append({'key':book['key'],'field':'series','basis':'Crossref container-title normalized to BibTeX series for a book'})
doi='10.48550/arXiv.2301.13618'
url='https://api.datacite.org/dois/'+urllib.parse.quote(doi,safe='')
req=urllib.request.Request(url,headers={'User-Agent':'AcademicBibliographyVerification/1.0'})
raw=json.load(urllib.request.urlopen(req,timeout=35))['data']['attributes']
authors=[]
for c in raw['creators']:
    if c.get('givenName') and c.get('familyName'):
        authors.append(c['givenName']+' '+c['familyName'])
    else:
        name=c['name']
        authors.append(' '.join(reversed(name.split(', ',1))) if ', ' in name else name)
fields={'author':' and '.join(authors),'title':protect_title(raw['titles'][0]['title']),
        'year':str(raw['publicationYear']),'doi':doi,'url':'https://arxiv.org/abs/2301.13618',
        'eprint':'2301.13618','archiveprefix':'arXiv','primaryclass':'cs.LG',
        'note':'Preprint; arXiv v1, 31 January 2023'}
record={'id':'R17','label':'ASET','key':'Castellano2023scheduling','type':'misc',
        'fields':fields,'source':url,'checked':'2026-10-06','raw':raw}
data['records']=[r for r in data['records'] if r['id'] != 'R17']
data['records'].append(record)
entries.append({'type':'misc','key':record['key'],'fields':fields})
data['bibliography_enrichment']=changes
(root/'metadata_sources.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(root/'references_enriched.bib').write_text('\n\n'.join(render_entry(e['type'],e['key'],e['fields']) for e in entries)+'\n',encoding='utf-8')
print(json.dumps({'entries':len(entries),'enrichment':changes,'ASET':fields},ensure_ascii=False,indent=2))

