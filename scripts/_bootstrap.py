"""scripts/ 의 스크립트가 프로젝트 루트의 모듈을 import 할 수 있게 경로를 잡는다."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
