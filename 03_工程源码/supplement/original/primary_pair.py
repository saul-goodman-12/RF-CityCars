"""Direct paired_ap cross-check of the primary comparison without precomputed AP blocks."""
from score_panel import LOCAL,REC,HERE,read,sha,csvread,labels,get,save,evaluate,paired_ap,images,image_id
def main():
    pair={}
    scores={}
    names=images('fresh')
    gt,ids=labels('fresh')
    info=read(REC/'fit_comparison.json')
    for key in ['T384','T672']:
        table=csvread(REC/f'detect_{key}_fresh.csv')
        assert [t['filename'] for t in table]==names
        rows=[]
        for i,name in enumerate(names):
            path=LOCAL/'pred/fresh'/key/f'{i:03d}.json.gz'
            assert sha(path)==table[i]['sha']
            r=get(path)
            assert (r['filename'],r['iid'])==(name,image_id('fresh',i))
            assert r['meta']['sha']==info['versions'][key] and r['meta']['code']==sha(HERE/'infer.py')
            assert r['meta']['plan']==info['protocol']
            rows.extend(r['rows'][key+'_672'])
        summary,match=evaluate(gt,rows,'mask',{'all':ids['all']})
        scores[key]=summary['all']['AP']*100
        pair[key]=match
        print(key,scores[key],flush=True)
    result=paired_ap(pair,ids['all'],1000)['T672-T384']
    change=result['estimate']*100
    assert abs(change-scores['T672']+scores['T384'])<1e-9
    rec=dict(scope='fresh 240, Mask AP, inference 672',candidate=scores['T672'],reference=scores['T384'],
            delta=change,low=result['interval'][0]*100,high=result['interval'][1]*100,draws=1000,script=sha(HERE/'primary_pair.py'))
    print(rec,flush=True)
    save(REC/'primary_direct.json',rec)
if __name__=='__main__':main()
