import sqlite3
import sqlite_vec
import numpy as np
import struct
import re
from typing import List


def serialize_f32(vector: List[float]) -> bytes:
    """serializes a list of floats into a compact "raw bytes" format"""
    return struct.pack("%sf" % len(vector), *vector)


db = sqlite3.connect(r"D:\hjf\academic-recommendation-system\backend\data\papers.db")
db.enable_load_extension(True)
sqlite_vec.load(db)
db.enable_load_extension(False)

sqlite_version, vec_version = db.execute(
    "select sqlite_version(), vec_version()"
).fetchone()
print(f"sqlite_version={sqlite_version}, vec_version={vec_version}")
'''
db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS vec_papers USING vec0(vector_id INTEGER PRIMARY KEY, embedding float[1024])")

all_vectors = np.load(r"D:\hjf\academic-recommendation-system\embedded_data\all_vectors.npy")

with db:
    # 如果表已包含全部向量则跳过插入（方便反复运行测试）
    try:
        existing = db.execute("SELECT COUNT(*) FROM vec_papers").fetchone()[0]
    except Exception:
        existing = 0

    if existing >= len(all_vectors):
        print(f"vec_papers already has {existing} vectors; skipping insertion")
    else:
        for index, vector in enumerate(all_vectors):
            if index % 1000 == 0:
                print(f"Processing index: {index}")
            db.execute(
                "INSERT OR REPLACE INTO vec_papers(vector_id, embedding) VALUES (?, ?)",
                [index, serialize_f32(vector.tolist())],
            )

print(f"Total vectors inserted: {len(all_vectors)}")

query = [0.5] * 1024

rows = db.execute(
    """
      SELECT
        vector_id,
        distance
      FROM vec_papers
      WHERE embedding MATCH ?
      ORDER BY distance
      LIMIT 3
    """,
    [serialize_f32(query)],
).fetchall()

print("Test query results:")
print(rows)

db.close()
'''

def deserialize_f32(b: bytes) -> np.ndarray:
    """从数据库字节反序列化为 float32 向量"""
    return np.frombuffer(b, dtype=np.float32)


def build_author_vectors(db_path: str = r"D:\hjf\academic-recommendation-system\backend\data\papers.db"):
    """
    构建作者向量，通过聚合作者所有论文的向量来计算作者的平均向量表示
    使用学者表中的vector_id作为作者向量表的主键
    """
    # 连接数据库
    db = sqlite3.connect(db_path)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)

    # 确保作者向量表存在
    db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS vec_authors USING vec0(author_id INTEGER PRIMARY KEY, embedding float[1024])")

    # 查询所有论文及其作者的向量信息，通过学者表获取vector_id
    rows = db.execute(
        """
        SELECT s.vector_id, vp.embedding
        FROM vec_papers vp
        LEFT JOIN papers p ON p.vector_id = vp.vector_id
        LEFT JOIN paper_authors pa ON p.paper_id = pa.paper_id
        LEFT JOIN scholars s ON s.scholar_id = pa.scholar_id
        WHERE s.vector_id IS NOT NULL AND vp.embedding IS NOT NULL
        """
    ).fetchall()

    print(f"开始处理 {len(rows)} 条论文-作者关系记录...")

    # 计算每个作者的所有论文向量之和以及数量
    sums = {}
    counts = {}

    processed = 0
    for vector_id, emb_bytes in rows:
        if emb_bytes is None:
            continue
        
        # 反序列化向量
        vec = deserialize_f32(emb_bytes)
        
        # 累加向量
        if vector_id in sums:
            sums[vector_id] += vec
            counts[vector_id] += 1
        else:
            sums[vector_id] = vec.copy()
            counts[vector_id] = 1
            
        processed += 1
        if processed % 10000 == 0:
            print(f"已处理 {processed}/{len(rows)} 条记录")

    print(f"共收集到 {len(sums)} 位不同作者的信息")

    # 计算平均向量并插入到数据库
    with db:
        inserted_updated_count = 0
        for vector_id, total in sums.items():
            # 计算平均向量
            cnt = counts[vector_id]
            avg = (total / cnt).astype(np.float32)
            
            # 序列化平均向量
            emb_bytes = serialize_f32(avg.tolist())
            
            # 更新或插入作者向量，使用学者表的vector_id作为主键
            row = db.execute(
                "SELECT 1 FROM vec_authors WHERE author_id = ?", (vector_id,)
            ).fetchone()
            
            if row is not None:
                # 如果已存在，则更新
                db.execute(
                    "UPDATE vec_authors SET embedding = ? WHERE author_id = ?",
                    (emb_bytes, vector_id),
                )
            else:
                # 如果不存在，则插入
                db.execute(
                    "INSERT INTO vec_authors(author_id, embedding) VALUES (?, ?)",
                    (vector_id, emb_bytes),
                )
                
            inserted_updated_count += 1
            if inserted_updated_count % 1000 == 0:
                print(f"已插入/更新 {inserted_updated_count} 位作者的向量")

    print(f"成功插入/更新 {len(sums)} 位作者的向量到 vec_authors 表")
    db.close()


if __name__ == '__main__':
    build_author_vectors()
    print("作者向量构建完成！")         
