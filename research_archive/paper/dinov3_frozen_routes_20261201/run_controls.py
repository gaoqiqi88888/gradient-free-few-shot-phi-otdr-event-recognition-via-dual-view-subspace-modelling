"""Matched-depth diagnostic, no new candidate selection."""
import json,time,shutil
import run_routes as r
def main():
    r.torch.set_num_threads(6);r.b.threadpool_limits(6)
    lock=r.R/'control_lock.json'
    if not lock.exists():
        lock.write_text(json.dumps(dict(method='shrink25_l4',groups=20,K=r.KS,declared_at=time.time(),pilot_seen=True,test_candidate_scores_seen=False,changes_selection=False),indent=2),encoding='utf-8')
    method='shrink25_l4'
    for part in ['support','validation','test']:
        receipt=r.R/'checks'/f'extraction_{part}.json'
        backup=r.R/'checks'/f'extraction_{part}_primary.json'
        if receipt.exists() and not backup.exists():shutil.copy2(receipt,backup)
        r.extract(part,[method])
    for part in ['validation','test']:
        r.score(method,part,20)
        scores=(2*r.load_scores(method,part,'log_stft',20)+r.load_scores(method,part,'reshape64',20))/3
        r.np.savez_compressed(r.R/'predictions'/f'{method}_{part}_20.npz',predictions=scores.argmin(-1),scores=scores,query_indices=r.b.PARTS[part],query_labels=r.b.a.Y[r.b.PARTS[part]],shots=r.KS,seeds=r.np.arange(20))
        rows=[];y=r.b.a.Y[r.b.PARTS[part]]
        for s in range(20):
            for j,k in enumerate(r.KS):
                p=scores[s,j].argmin(-1)
                rows.append(dict(method=method,split=part,groups=20,seed=s,K=k,f1=100*r.f1_score(y,p,average='macro'),accuracy=100*r.accuracy_score(y,p),ba=100*r.balanced_accuracy_score(y,p)))
        path=r.R/'reports'/f'raw_{part}_20.csv'
        df=r.pd.read_csv(path)
        r.pd.concat([df[df.method!=method],r.pd.DataFrame(rows)]).to_csv(path,index=False)
    r.dump('controls_complete.json',dict(method=method,evaluations=120,neural_updates=0,seconds=time.time()-r.START))
if __name__=='__main__':main()
