# 学术推荐系统

## 项目简介

针对学校科研中心难以在校外跨学科科研合作中快速精准匹配校内学者的问题，利用全校师生发表论文数据，构建基于RAG架构的智能推荐系统，提高寻找相关学者的速度和精度。

## 功能特点

- 📚 **智能论文检索**：基于研究方向关键词进行语义搜索
- 👨‍🏫 **学者精准推荐**：根据研究领域、学者ID或姓名进行匹配
- 🎯 **多维度排序**：综合考虑时效性、相关性和论文数量
- 🌐 **Web界面**：提供直观易用的用户界面
- 📊 **实时反馈**：流式返回搜索结果和进度信息
- 🔄 **对话式交互**：支持多轮对话和上下文理解
- 🤖 **智能推理模式**：基于ReAct的多步推理，通过思考-行动-观察循环深度分析学术数据

## 技术架构

项目采用RAG（检索增强生成）架构，结合LangGraph实现复杂的工作流管理。

```mermaid
graph TD
    A[route_node] --> B[field_search_node]
    A --> C[id_search_node]
    A --> D[name_search_node]
    A --> E[clarification_node]
    B --> F{results}
    C --> F
    C --> A
    D --> A
    D --> F
    E --> A
    F --> G[generation_node]
    G --> H[feedback]
    H --> A
```

## 示例

![检索的过程中会实时显示搜索进度](backend/html_templates/示例-检索中.png)
![检索的过程会阶段性展示结果](backend/html_templates/示例-阶段性结果.png)
![检索完成](backend/html_templates/示例-领域检索结果.png)
![重名的学者会提供所有匹配的结果](backend/html_templates/示例-重名学者检索.png)
![学工号检索结果](backend/html_templates/示例-学工号检索.png)
![智能推理界面](backend/html_templates/示例-智能推理.png)
![智能推理的过程会展示工具调用结果和反思过程](backend/html_templates/示例-智能推理过程.png)
![智能推理会基于检索的内容生成一个学术报告](backend/html_templates/示例-智能推理结果.png)
![智能推理可以进行连续的对话](backend/html_templates/示例-智能推理连续对话.png)

## 功能说明

- **领域检索**：通过qwen-flash对用户输入进行问题转写，使用text-embedding-v4模型进行向量表示，使用qwen3-rerank模型进行精排，并综合考虑论文时效性、相关性和学者数量对结果进行重排得到最终的推荐列表
  - **HyDE**：利用大语言模型对用户输入进行问题转写，生成假设的介绍
  - **学者排序**：基于多维度指标（论文相关性、发表时间、论文数量等）对学者进行智能排序
- **学者检索**：根据学者姓名、ID进行匹配，返回搜索的学者以及相关学者
  - **姓名检索**：支持模糊匹配，处理重名情况，返回所有匹配的学者
  - **ID检索**：通过学工号精确匹配，返回指定学者的详细信息
- **对话式交互**：支持多轮对话，理解上下文，提供连续的搜索体验，并可以开启新的搜索会话
- **实时进度反馈**：流式返回搜索结果，实时显示搜索进度和耗时
- **论文详情展示**：展示每篇论文的标题、作者、发表时间、关键词、期刊/会议等信息
- **智能推理模式**：采用ReAct工作流，通过"思考-行动-观察"循环进行深度学术分析
  - **多步推理**：系统能够分解复杂查询，逐步执行多个检索和分析步骤
  - **动态规划**：根据初步结果调整后续检索策略，提高结果相关性
  - **反思机制**：对每次工具调用结果进行评估，决定下一步行动
  - **可视化推理过程**：实时展示思考步骤、工具调用和结果分析过程

### 技术栈

- **后端**：Python、FastAPI、LangGraph
- **数据库**：PostgreSQL（使用pgvector扩展支持向量搜索）
- **前端**：HTML、JavaScript、Jinja2模板
- **AI技术**：嵌入模型（Embedding）、大语言模型（LLM）

## 项目结构

```
academic-recommendation-system/
├── backend/              # 后端代码
│   ├── html_templates/   # Web界面模板
│   ├── academic_author_search.py          # 学者ID搜索
│   ├── academic_author_search_by_name.py  # 学者姓名搜索
│   ├── academic_paper_search.py           # 论文搜索
│   ├── agent.py                           # LangGraph代理
│   ├── author_rerank.py                   # 学者排序
│   ├── embedding.py                       # 文本嵌入
│   ├── intent_detect.py                   # 意图识别
│   ├── intelligent_agent.py               # 智能推理引擎
│   ├── llm_explain.py                     # LLM解释生成
│   ├── query_expand.py                    # 查询扩展
│   ├── web_app.py                         # Web应用
│   └── run.bat                            # 运行脚本
├── embedded_data/        # 本地向量/FAISS离线文件（可选）
├── .gitignore
├── README.md
└── README.en.md
```

## 快速开始

### 环境要求

- Python 3.8+
- PostgreSQL 14+（需安装 pgvector 扩展）
- 相关Python依赖包

### 安装步骤

1. **克隆仓库**

```bash
git clone git@gitee.com:yellowjf/academic-recommendation-system.git
cd academic-recommendation-system
```

2. **安装依赖**

```bash
pip install -r requirements.txt
```

3. **配置数据库**

- 在 `.env` 中配置 PostgreSQL 连接串：

```bash
DATABASE_URL=postgresql://academic_app:AcademicApp_2026!@localhost:5432/academic_recommendation
```

- 初始化 PostgreSQL/pgvector schema：

```bash
python backend/init_postgres_schema.py
```

- 如果要从现有 SQLite 数据库迁移历史数据：

```bash
python backend/migrate_sqlite_to_postgres.py --sqlite backend/data/papers.db --reset --batch-size 1000
```

- 如需从 Excel 重新构建数据库，请运行相关数据处理脚本；新数据会写入 PostgreSQL 和 pgvector 向量表。

4. **启动应用**

```bash
# Linux/Mac
cd backend
python web_app.py
```

5. **访问应用**

打开浏览器访问：`http://114.212.173.90:16787/`
需要在南京大学校园网环境下访问。

## 使用方法

### Web界面

1. 在搜索框中输入研究领域关键词、学者姓名或ID
2. 点击搜索按钮
3. 查看推荐学者列表及其相关论文

### 智能推理模式

1. 从主页点击智能推理模式按钮进入智能推理模式
2. 输入复杂的学术问题或研究需求
3. 系统将通过多步推理分析相关论文和学者
4. 实时查看思考过程、工具调用和分析结果
5. 获得综合性的学术推荐报告

## 核心功能模块

### 1. 论文搜索

```python
def paper_search(
    db_path: str,                  # 兼容旧参数；现在作为DATABASE_URL覆盖值
    query: str,                    # 查询文本
    top_k: int = 5,                # 返回结果数量
    test_mode: bool = True         # 测试模式
) -> List[Tuple]:
    # 返回论文搜索结果
```

### 2. 学者ID搜索

```python
def author_search(
    db_path: str,                  # 兼容旧参数；现在作为DATABASE_URL覆盖值
    scholar_id: str,               # 学者ID
    top_k: int = 5,                # 返回结果数量
    test_mode: bool = True         # 测试模式
) -> List[Tuple]:
    # 返回学者搜索结果
```

### 3. 学者姓名搜索

```python
def search_author_by_name(
    db_path: str,                  # 兼容旧参数；现在作为DATABASE_URL覆盖值
    author_name: str,              # 学者姓名
    top_k: int = 5,                # 返回结果数量
    test_mode: bool = True         # 测试模式
) -> List[Tuple]:
    # 返回学者姓名模糊匹配结果
```

### 4. 学者排序

```python
def author_rerank(
    db_path: str,                  # 兼容旧参数；现在作为DATABASE_URL覆盖值
    paper_results: List[Tuple],    # 论文搜索结果
    original_query: str = None,    # 原始查询
) -> List[Dict]:
    # 返回排序后的学者列表
```

### 5. 智能推理引擎

```python
class AgentEngine:
    """智能推理引擎"""
    
    def execute(self, query: str, llm_context: List[Dict[str, Any]] = None, callback=None) -> AgentState:
        """
        执行智能体推理流程，通过多步思考和工具调用深度分析学术数据
        
        参数:
            query: str - 用户输入
            llm_context: List[Dict[str, Any]] - 上下文信息，默认为None
            callback: function - 回调函数，用于实时返回推理过程，默认为None
        
        返回:
            AgentState - 包含推理结果和过程的状态对象
        """
        # 执行智能体推理流程，通过多步思考和工具调用深度分析学术数据
```

## 数据结构

### 1. 论文数据

| 字段名 | 类型 | 描述 |
|--------|------|------|
| paper_id | 字符串 | 论文唯一标识符 |
| title | 字符串 | 论文标题 |
| keywords | 字符串 | 关键词（逗号分隔） |
| abstract | 字符串 | 论文摘要 |
| authors | 字符串 | 作者列表（分号分隔） |
| conference | 字符串 | 发表会议/期刊名称 |
| year | 字符串 | 发表年份 |

### 2. 学者数据

| 字段名 | 类型 | 描述 |
|--------|------|------|
| scholar_id | 字符串 | 学者唯一标识符 |
| name | 字符串 | 学者姓名 |
| department | 字符串 | 所属院系/部门 |
| paper_count | 整数 | 发表论文数量 |
| llm_explain | 文本 | 基于LLM的学者介绍 |

### 3. 学者-论文链接数据

| 字段名 | 类型 | 描述 |
|--------|------|------|
| scholar_id | 字符串 | 学者唯一标识符 |
| paper_id | 字符串 | 论文唯一标识符 |

## 配置说明

### 数据库配置

通过 `.env` 或环境变量配置：

```bash
DATABASE_URL=postgresql://academic_app:AcademicApp_2026!@localhost:5432/academic_recommendation
```

现有 `backend/data/papers.db` 仅作为历史数据迁移源使用。

### Web服务配置

- 主机：0.0.0.0
- 端口：16787
- 支持热重载

## 贡献指南

1. **Fork** 本仓库
2. **创建** 功能分支 (`git checkout -b feature/AmazingFeature`)
3. **提交** 更改 (`git commit -m 'Add some AmazingFeature'`)
4. **推送** 到分支 (`git push origin feature/AmazingFeature`)
5. **开启** Pull Request

## 联系方式

- 项目链接：[https://gitee.com/yellowjf/academic-recommendation-system](https://gitee.com/yellowjf/academic-recommendation-system)
- 邮箱：502025020158@smail.nju.edu.cn

## 致谢

- 感谢信息管理学院闵超副教授提供的项目支持
- 感谢熊宇宸，李子冉，孟昭轩同学对项目的贡献
- 感谢 [pgvector](https://github.com/pgvector/pgvector) 提供的 PostgreSQL 向量搜索能力
- 感谢 LangGraph 团队提供的工作流管理框架


---

⭐️ 如果您觉得本项目有帮助，请给它一个星标！
