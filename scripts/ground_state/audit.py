from pathlib import Path
import csv,json
root=Path(__file__).resolve().parent
rows=list(csv.DictReader((root/'labels.csv').open(encoding='utf-8-sig')))
assert all(r['level_order']=='1.0' and float(r['level_energy_keV'])==0 for r in rows)
assert len({(r['z'],r['n']) for r in rows})==len(rows)
result={}
for task in ('spin','parity','joint'):
 path=root/f'{task}_list.csv'
 if not path.exists(): continue
 selected=list(csv.DictReader(path.open(encoding='utf-8-sig')))
 expected=[r for r in rows if (r['spin'] and r['parity']) if task=='joint'] if task=='joint' else [r for r in rows if r[task]]
 assert {r['row_id'] for r in selected}=={r['row_id'] for r in expected}
 train={(r['z'],r['n']) for r in selected if r['split']=='train'}
 test={(r['z'],r['n']) for r in selected if r['split']=='test'}
 assert train.isdisjoint(test)
 result[task]={'rows':len(selected),'train_nuclides':len(train),'test_nuclides':len(test)}
print(json.dumps(result,indent=2))
