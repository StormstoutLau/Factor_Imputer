# -*- coding: utf-8 -*-
"""
面板分层插补策略
结合截面和时序信息的分层插补方法
"""

import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

try:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
except ImportError:
    StandardScaler = None
    PCA = None

try:
    from core.base import BaseImputer
except ImportError:
    from ..core.base import BaseImputer
