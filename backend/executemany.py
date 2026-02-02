import sqlite3
import sqlite_vec
from sqlite_vec import serialize_float32
import numpy as np

all_vectors = np.load(r"D:\hjf\academic-recommendation-system\embedded_data\all_vectors.npy")
conn = sqlite3.connect(r"D:\hjf\academic-recommendation-system\backend\data\papers.db")

# 1. 启用扩展并优化数据库配置
conn.enable_load_extension(True)
sqlite_vec.load(conn)
conn.enable_load_extension(False)

conn.execute("PRAGMA journal_mode=WAL;")
conn.execute("PRAGMA synchronous=NORMAL;")
conn.execute("PRAGMA cache_size=-200000;")

# 2. 准备参数列表，将 vector_id 和序列化后的向量对应起来
# 假设你的 all_vectors 的索引正好对应 vector_id
params = [(serialize_float32(vector), idx) for idx, vector in enumerate(all_vectors)]

# 3. 使用 executemany 一次性执行所有更新
# 它会自动进行预处理和参数绑定，非常高效
try:
    conn.execute("BEGIN TRANSACTION;")
    # executemany 会高效地复用预处理语句
    conn.executemany(
        "UPDATE papers SET embedding = ? WHERE vector_id = ?",
        params
    )
    conn.execute("COMMIT;")
    print("All updates completed successfully.")

except Exception as e:
    conn.execute("ROLLBACK;")
    print(f"An error occurred: {e}")
    raise
finally:
    conn.close()