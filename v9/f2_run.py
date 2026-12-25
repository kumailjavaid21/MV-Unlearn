"""Run F2: fresh processes at 1/4/8 BLAS threads (main env) and the second environment, then compare."""
from . import pkg_f

MAIN = r'C:\Users\Kumail\AppData\Local\Programs\Python\Python311\python.exe'
ALT = r'D:\MAS_genAI\venv_v9_alt\Scripts\python.exe'
STACKS = [('threads1', MAIN, 1), ('threads4', MAIN, 4), ('threads8', MAIN, 8), ('alt_env', ALT, 1)]

if __name__ == '__main__':
    pkg_f.export_inputs()
    pkg_f.run_f2(STACKS)
    pkg_f.compare_f2(STACKS)
