import importlib.util,json,os,subprocess,sys,unittest
from s1_process_title import TITLE
from s1_supervisor import is_owned,signal_owned
import signal

@unittest.skipUnless(importlib.util.find_spec('setproctitle'),'isolated title package not available')
class TitleTests(unittest.TestCase):
 def test_exact_title_preserves_token_and_same_named_peer_is_foreign(self):
  script='from s1_process_title import set_training_title; import json,time; print(json.dumps(set_training_title()),flush=True); time.sleep(60)'
  token='title-test-owned-token'
  child=subprocess.Popen([sys.executable,'-c',script],stdout=subprocess.PIPE,text=True,
   env=dict(os.environ,S1_ATTEMPT_TOKEN=token,SPT_NOENV='1'),start_new_session=True)
  peer=subprocess.Popen([sys.executable,'-c',script],stdout=subprocess.PIPE,text=True,
   env={k:v for k,v in dict(os.environ,SPT_NOENV='1').items() if k!='S1_ATTEMPT_TOKEN'},start_new_session=True)
  try:
   a=json.loads(child.stdout.readline());b=json.loads(peer.stdout.readline())
   self.assertEqual(a['actual'],TITLE);self.assertEqual(b['actual'],TITLE)
   self.assertTrue(a['ownership_token_preserved']);self.assertTrue(is_owned(child.pid,token,child.pid))
   self.assertFalse(is_owned(peer.pid,token,child.pid))
   self.assertEqual(signal_owned(token,child.pid,signal.SIGTERM),[child.pid]);child.wait(timeout=10)
   self.assertIsNone(peer.poll())
  finally:
   for p in (child,peer):
    if p.poll() is None:p.terminate()
    p.wait(timeout=10);p.stdout.close()
if __name__=='__main__':unittest.main()
