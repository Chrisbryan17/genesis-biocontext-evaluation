from pathlib import Path
import hashlib,json,shutil,subprocess,sys,tempfile
B=Path(__file__).parent
expected='eaf521bb92487a103dd70f81ed015a9d34908170ce04ea559b70375bebd00f8b'
assert hashlib.sha256((B/'partial_label_audit.py').read_bytes()).hexdigest()==expected
with tempfile.TemporaryDirectory() as tmp:
 t=Path(tmp);shutil.copyfile(B/'partial_label_audit.py',t/'audit.py');(t/'spec.json').write_text(json.dumps({'seed':20261230,'cases':256,'work':str(t)}))
 for mode in ('run','verify'):subprocess.run([sys.executable,str(t/'audit.py'),mode],check=True)
 summary=json.loads((t/'summary.json').read_text())
 assert summary['verified_intervals']==2758 and summary['enumerated_completions']==18336
 assert summary['max_abs_error']<1e-11 and summary['adversarial_missingness_abstains'] and summary['baseline_exact_equality']
 print(json.dumps(summary,indent=2,sort_keys=True))
subprocess.run([sys.executable,'-m','unittest','-v','test_runtime'],cwd=B,check=True)