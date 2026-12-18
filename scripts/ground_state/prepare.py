import csv, collections
from pathlib import Path
root=Path('outputs')
source=Path.home()/'Downloads/nudat/master/nudat_master_simplified_91.csv'
rows=list(csv.DictReader(source.open(encoding='utf-8-sig')))
zero=[r for r in rows if r['level_energy_keV']=='0.0']
print('zero offsets',collections.Counter(r['level_energy_offset'] for r in zero))
ground=[r for r in zero if r['level_order']=='1.0' and not r['level_energy_offset']]
print('ground',len(ground),'excluded first offsets',[r['name'] for r in zero if r['level_order']=='1.0' and r['level_energy_offset']])
with (root/'ground_state/master_ground_state.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(ground)
labels=list(csv.DictReader((root/'spin_parite/labels.csv').open(encoding='utf-8-sig')))
keys={(r['z'],r['n'],r['level_order']) for r in ground}
labels=[r for r in labels if (r['z'],r['n'],r['level_order']) in keys]
for r in labels:r['category']=('E' if int(r['z'])%2==0 else 'O')+('E' if int(r['n'])%2==0 else 'O')
with (root/'ground_state/labels.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=labels[0].keys());w.writeheader();w.writerows(labels)
assert len({(r['z'],r['n']) for r in labels})==len(labels)
