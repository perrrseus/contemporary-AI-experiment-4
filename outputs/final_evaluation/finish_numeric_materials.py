"""Follow the existing queue, then recover timing and build numerical materials."""
from pathlib import Path
import ctypes,json,os,subprocess,sys,time
from filelock import FileLock,Timeout

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]

def main():
    with FileLock(str(OUT/'finish_numeric_materials.lock'),timeout=0):
        # Temporary idle-sleep prevention, no persisted power setting changes.
        # Explicit user sleep/shutdown still takes priority.
        awake=ctypes.windll.kernel32.SetThreadExecutionState
        awake(0x80000001)
        previous=None
        try:
            while True:
                s=json.loads((OUT/'status.json').read_text(encoding='utf-8'))
                state=(s['status'],s.get('task'))
                if state!=previous:
                    print(time.strftime('%Y-%m-%d %H:%M:%S'),*state,flush=True);previous=state
                if state[0]=='stopped_with_error':raise RuntimeError('Main queue stopped: inspect its preserved log')
                if state[0]=='all_evaluations_completed':break
                time.sleep(10)
            # Main process writes its completion status immediately before releasing this lock.
            with FileLock(str(OUT/'evaluation.lock'),timeout=60):pass
            env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env['PYTHONIOENCODING']='utf-8'
            for name in ['recover_timing.py','build_materials.py']:
                print('START',name,flush=True)
                subprocess.run([sys.executable,'-u',str(OUT/name)],cwd=ROOT,env=env,check=True)
            print('NUMERICAL_MATERIALS_READY; qualitative case review and final audit remain.',flush=True)
        finally:awake(0x80000000)

if __name__=='__main__':main()
