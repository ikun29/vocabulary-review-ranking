from pathlib import Path
import csv, hashlib, math
root=Path(__file__).resolve().parent
for line in (root/'SHA256SUMS').read_text().splitlines():
    expected,name=line.split('  ',1)
    if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected: raise ValueError(name)
def read(name):
    with open(root/'results'/(name+'.csv'),encoding='utf8') as f: return list(csv.reader(f))[1:]
assert len(read('table_cells'))==519
assert len(read('regret_intervals'))==4
for cohort in ('app','mai'):
    data={r[1]:list(map(float,r[2:])) for r in read('policies') if r[0]==cohort}
    assert len(data)==16
    best=list(map(max,zip(*(v[2:] for v in data.values()))))
    assert len(best)==12
    for name,v in data.items():
        for j,n in enumerate((9,12)):
            regret=max(best[i]-v[2+i] for i in range(n))
            assert math.isclose(regret,v[j],abs_tol=1e-9),(cohort,name,n)
    print(cohort,'9-environment regret reduction (%)',round(100*(1-data['ens'][0]/data['pureP'][0]),1))
print('Checksums and 64 regret estimates verified.')
