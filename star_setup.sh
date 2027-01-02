# The plugin's engine and its networks onto a free cloud PC, from the addresses and checksums in the plugin's own Setup. star_setup.sh <cpu|cu126> <environment>
set -e; cd "$(dirname "$0")"; [ -d app ] || git clone -q -b test-3 https://github.com/studiomiguelrecords-stack/beat-deconstructor app
command -v ffmpeg >/dev/null || (sudo apt-get -qq update; sudo apt-get -qq install -y ffmpeg) >/dev/null
pip install -q uv 2>/dev/null; uv venv -q --python 3.12 "$2"; uv pip install -q --python "$2/bin/python" torch==2.14.1 --index-url "https://download.pytorch.org/whl/$1"; uv pip install -q --python "$2/bin/python" -r app/engine/requirements.txt
"$2/bin/python" - <<'P'
import re,subprocess,hashlib,sys; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
def get(m):
    u,f,h=m; f=Path(f.replace('$To','app/engine').replace('$tmp','tmp').replace('\\','/')); f.parent.mkdir(parents=True,exist_ok=True)
    if not f.exists(): subprocess.run(['curl','-fsSL','--retry','3','-o',str(f),u],check=True)
    assert hashlib.file_digest(open(f,'rb'),'sha256').hexdigest()==h,f
L=re.findall(r"Get-Model '([^']+)' \"([^\"]+)\" '([0-9a-f]{64})'",Path('app/setup.ps1').read_text('utf8')); assert len(L)==9,len(L)
list(ThreadPoolExecutor(4).map(get,L)); subprocess.run([sys.executable,'-I','app/engine/run.py','shrink','tmp/shifted.ckpt'],check=True,stdout=subprocess.DEVNULL); Path('tmp/shifted.ckpt').unlink()
P
echo "ready: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | tr '\n' ' ') $(nproc) cores"
