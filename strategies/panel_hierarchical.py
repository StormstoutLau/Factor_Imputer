# -*- coding: utf-8 -*-
"""
面板分层插补策略
结合截面和时序信息的分层插补方法
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional, Union
from scipy import stats
import warnings
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
except ImportError:
    StandardScaler = None
    PCA = None

try:
    from core.base import BaseImputer
except ImportError:
    from ..core.base import BaseImputer
