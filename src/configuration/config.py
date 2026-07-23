from pathlib import Path
import os
import dotenv
dotenv.load_dotenv() # 加载环境变量，通过langsmith来记录每次调用数据
# 数据库配置（敏感信息从 .env 读取，避免明文入库）
MYSQL_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "port": int(os.getenv("MYSQL_PORT", "3306")),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", ""),
    "database": os.getenv("MYSQL_DATABASE", "smart_edu"),
}

NEO4J_CONFIG = {
    "uri": os.getenv("NEO4J_URI", "neo4j://localhost"),
    "auth": (os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "")),
}

# 路径配置
ROOT_DIR = Path(__file__).parent.parent.parent
WEB_STATIC_DIR = ROOT_DIR / "src" / "backend" /"templates"
# EMBEDDING_MODEL_PATH = ROOT_DIR / "pretrained" / "bge-base-zh-v1.5"
EMBEDDING_MODEL_PATH = "D:\\my_models\\bge-base-zh-v1.5"
VECTOR_STORE_DIR = ROOT_DIR / 'data' / 'vectorstore'
# 其他配置
AGENT_WITH_MEMORY = True
AGENT_STREAM_OUTPUT = True