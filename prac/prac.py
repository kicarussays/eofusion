# %%
import os
import numpy as np
import pandas as pd
import ray
import modin.pandas as mpd

# ray.init(num_cpus=64)



# %%


import datetime
import femr
import pandas as pd
import ossaudiodev
import pandas as pd
import numpy as np
import csv
import time
from sklearn.model_selection import train_test_split
import os
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import mean_squared_error
import logging
import pickle
import re
from scipy.stats import spearmanr
from scipy.stats import zscore
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset





# %%

tmp1 = pd.read_csv('/remote/home/jmkim96/data/medrep/concept_idx.csv')
tmp2 = pd.read_csv('/remote/home/jmkim96/data/medrep/unk_concept_idx.csv')


# %%

len(set(set(tmp1['concept_id']) & set(tmp2['concept_id'])))



# %%
tmp2.shape



# %%
import os
import duckdb
import pandas as pd

abspath = '/remote/home/jmkim96/projects/eofusion/'
dpath = '/remote/home/jmkim96/data/omop_deid/'
spath = '/remote/home/jmkim96/projects/eofusion/usedata/su/'
cpath = '/remote/home/jmkim96/data/concept/'
os.makedirs(spath, exist_ok=True)

# DuckDB 연결 — 디스크 기반 DB로 만들면 메모리 부족 시 알아서 spill
con = duckdb.connect(os.path.join(abspath, 'trashbin/omop.duckdb'))
con.execute("PRAGMA threads=128")  # 360 다 쓰면 오히려 느려질 수 있음. 64~128 권장
con.execute(f"PRAGMA temp_directory='{os.path.join(abspath, 'trashbin/duckdb_tmp')}'")
con.execute("PRAGMA memory_limit='600GB'")  # 넉넉히, 초과분은 temp_directory로 자동 spill









# %%


tmp = con.execute(f"""
SELECT *
FROM read_parquet('/remote/home/jmkim96/projects/eofusion/usedata/su/allrecords_divided.parquet')
limit 10000
""").fetchdf()









# %%












