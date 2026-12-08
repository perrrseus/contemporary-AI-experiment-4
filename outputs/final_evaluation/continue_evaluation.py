"""Manual inference-only resume; no agent/API connection or training required."""
from pathlib import Path
import ctypes,json,os,subprocess,sys,threading,time
from filelock import FileLock

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]

def main():
    if '--check' in sys.argv:
        for name in ['run_evaluation.py','recover_timing.py','build_materials.py']:
            compile((OUT/name).read_text(encoding='utf-8'),str(OUT/name),'exec')
        with FileLock(str(OUT/'evaluation.lock'),timeout=0):pass
        with FileLock(str(OUT/'finish_numeric_materials.lock'),timeout=0):pass
        print('Launcher check passed; no evaluation was started.');return
    with FileLock(str(OUT/'manual_runner.lock'),timeout=0), FileLock(str(OUT/'finish_numeric_materials.lock'),timeout=0):
        with FileLock(str(OUT/'evaluation.lock'),timeout=0):pass
        awake=ctypes.windll.kernel32.SetThreadExecutionState
        awake(0x80000001)
        os.chdir(ROOT)
        env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8')
        stop=threading.Event()
        def progress():
            while not stop.wait(60):
                try:
                    paths=list((OUT/'logs').glob('progress_*.json'))
                    p=max(paths,key=lambda x:x.stat().st_mtime)
                    r=json.loads(p.read_text(encoding='utf-8'))
                    if time.time()-r['updated_unix']<120:
                        print('[progress]',Path(r['output']).name,'generated calls:',r['completed_generate_calls'],'(5 warmup + 3000 timing; A1 adds 1000 attention traces)',flush=True)
                except (OSError,ValueError,KeyError):pass
        threading.Thread(target=progress,daemon=True).start()
        try:
            for name in ['run_evaluation.py','recover_timing.py','build_materials.py']:
                print('\n===',name,'===',flush=True)
                subprocess.run([sys.executable,'-u',str(OUT/name)],cwd=ROOT,env=env,check=True)
            print('\nDONE: 12 test conditions, valid timing repeats, numerical tables and plots.\nRemaining: manual translation-case review, two attention heatmaps, final technical audit and report.\nNo training or original model/config/checkpoint changes.',flush=True)
        finally:
            stop.set();awake(0x80000000)

if __name__=='__main__':main()
