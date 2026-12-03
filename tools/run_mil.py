import os,runpy,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'code'),str(root/'experiments/mil')]
os.environ.setdefault('MIL_LCO_OUTPUT',str(root/'运行输出/mil_connected'))
runpy.run_path(str(root/'experiments/mil/mil_cross_lco_official.py'),run_name='__main__')
