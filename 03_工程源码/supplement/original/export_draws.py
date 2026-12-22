"""Make every reported bootstrap interval checkable without the images, torch or local weights."""
from paired import PANELS,KEYS,REC,read,save,table,sha,values,Path,np
def main():
    exported={}
    for panel in PANELS:
        stats=read(REC/f'{panel}_paired.json')
        assert stats['draws']==1000 and stats['seed']==1218
        mat={}
        for c in stats['comparisons']:
            metric=c['metric']
            for arm in ('candidate','reference'):
                key=c[arm]
                col=key+'__'+metric
                if col not in mat:mat[col]=values(panel,key,metric)['values']
                assert mat[col].shape==(1000,)
            delta=mat[c['candidate']+'__'+metric]-mat[c['reference']+'__'+metric]
            np.testing.assert_allclose(np.percentile(delta,[2.5,97.5]),[c['low'],c['high']],rtol=0,atol=1e-10)
        f=REC/f'{panel}_draws.csv'
        table(f,[dict(draw=i+1,**{k:float(z[i]) for k,z in mat.items()}) for i in range(1000)])
        exported[panel]=dict(sha=sha(f),columns=len(mat),comparisons=sha(REC/f'{panel}_paired.json'))
    save(REC/'export.json',dict(script=sha(Path(__file__)),exports=exported))
    print(exported)
if __name__=='__main__':main()
