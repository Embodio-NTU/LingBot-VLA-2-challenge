import json
from pathlib import Path
import tempfile
import unittest
import hashlib
from History.evaluation.reuse import select_sources
from History.evaluation.report import reuse_provenance


class FixedSourceSelection(unittest.TestCase):
    def test_report_requires_final_proof_and_rejects_changed_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);episode=root/'source';episode.mkdir()
            result=episode/'result.json';result.write_text('{"status":"valid","success":0}')
            contract=dict(kind='audited_reused_evidence_view',selection={'a':dict(source='prior_valid',episode=str(episode))},
                          source_rule='frozen',timeout_interpretation='infrastructure only',protocol_audit='audit',protocol_audit_sha256='sha')
            cp=root/'REUSE_CONTRACT.json';cp.write_text(json.dumps(contract))
            with self.assertRaisesRegex(ValueError,'not yet verified'):reuse_provenance(root)
            proof=dict(contract_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),episodes=[dict(id='a',source='prior_valid',
                       episode=str(episode),result_sha256=hashlib.sha256(result.read_bytes()).hexdigest())])
            (root/'REUSE_VERIFIED.json').write_text(json.dumps(proof))
            self.assertEqual(reuse_provenance(root)['counts'],dict(prior_valid=1,fixed_fill=0))
            result.write_text('{"status":"valid","success":1}')
            with self.assertRaisesRegex(ValueError,'result changed'):reuse_provenance(root)

    def test_reuse_successes_and_failures_but_fill_timeouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);full={};prior={};fill={}
            for i,(status,success) in enumerate([('valid',1),('valid',0),('runtime_error',0)]):
                key=str(i);p=root/key;p.mkdir();(p/'result.json').write_text(json.dumps(dict(status=status,success=success)))
                job=dict(id=key,seed=i);full[key]=dict(job=job,episode='/full/'+key)
                prior[key]=dict(job=job,episode=str(p))
            fill['2']=dict(job=full['2']['job'],episode=str(root/'future'))
            selected=select_sources(full,prior,fill)
            self.assertEqual([selected[str(i)]['source'] for i in range(3)],['prior_valid','prior_valid','fixed_fill'])
            with self.assertRaisesRegex(ValueError,'every and only'):select_sources(full,prior,{})
            (root/'future').mkdir();(root/'future/result.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'before any fill'):select_sources(full,prior,fill)


if __name__=='__main__':unittest.main()
