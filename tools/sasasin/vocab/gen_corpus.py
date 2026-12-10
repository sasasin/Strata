"""Ask the running engine varied Japanese / English / code questions; save reasoning + answers to corpus/gen_assistant.txt."""
import json, urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8080/v1/chat/completions"
JA = [
    "日本の四季の行事を、春夏秋冬それぞれ3つずつ紹介してください。", "確定申告で医療費控除を受ける手順を説明してください。",
    "新入社員向けに、報連相のコツを教えてください。", "猫を初めて飼う人が用意するものと注意点は？",
    "江戸時代の参勤交代が経済に与えた影響を説明して。", "肉じゃがの作り方を、分量つきで教えてください。",
    "取引先への納期遅延のお詫びメールを書いてください。", "住宅ローンの固定金利と変動金利の違いをわかりやすく。",
    "高血圧を防ぐ生活習慣について説明してください。", "京都を2泊3日で回る旅行プランを立てて。",
    "量子コンピュータの仕組みを高校生向けに説明して。", "子どもの読書習慣を育てるにはどうすればいい？",
    "地震が起きたときに家庭でやるべきことを時系列でまとめて。", "敬語の尊敬語と謙譲語の違いを例文つきで説明して。",
    "日本の少子高齢化の原因と対策について論じてください。", "源氏物語のあらすじを簡単に教えて。",
    "マンションの管理組合の役割は何ですか？", "転職活動の進め方を、在職中の人向けに教えて。",
    "梅雨の時期に洗濯物を早く乾かす方法は？", "日本の選挙制度（衆議院と参議院）の違いを説明して。",
    "Gitのブランチ戦略について、チーム開発の観点から日本語で説明してください。", "Linuxでディスク容量が足りなくなったときの調べ方を教えて。",
    "Pythonで非同期処理を書くときの注意点を日本語で解説して。", "Dockerとは何か、仮想マシンとの違いも含めて説明して。",
    "社内勉強会の案内文を書いてください。日時と場所は空欄で。", "俳句と川柳の違いを説明し、例を挙げてください。",
    "介護保険サービスの利用までの流れを教えてください。", "電気代を節約する方法を10個挙げて。",
    "会議の議事録の書き方のポイントは？", "日本酒の種類（純米、吟醸など）の違いを説明して。",
]
EN = [
    "Explain how TCP congestion control works, including slow start and fast recovery.", "What are the trade-offs between PostgreSQL and MongoDB?",
    "Summarize the causes of the French Revolution.", "How do I set up a Kubernetes deployment with a rolling update strategy?",
    "Explain the difference between processes and threads in operating systems.", "Write a short story about a robot learning to paint.",
    "What should I consider when choosing a laptop for machine learning?", "Explain how public-key cryptography works with an example.",
    "How does garbage collection work in Java and Go?", "Describe the steps to debug a memory leak in a Node.js service.",
    "What is the CAP theorem and why does it matter?", "Give me a weekly workout plan for a beginner.",
    "Explain how transformers use attention, without equations first, then with them.", "How do I write a good pull request description?",
    "Compare npm, pnpm and yarn for a monorepo.",
]
CODE = [
    "Write a Rust function that parses a CSV line with quoted fields, with tests.", "Write a TypeScript React hook that debounces a value.",
    "Write a bash script that backs up a directory with rotation of the last 7 copies.", "Write a Go HTTP server with graceful shutdown and a health endpoint.",
    "Write a C++ thread pool with a task queue and futures.", "Write a SQL query to find the top 3 customers by revenue per month, and explain it.",
    "Write a Python script that watches a folder and uploads new files to S3 with boto3.", "Write a CUDA kernel for a tiled matrix multiplication and explain the tiling.",
    "Write a Dockerfile and docker-compose.yml for a Flask app with Redis.", "Write a GitHub Actions workflow that runs pytest and ruff on push.",
    "Write a JavaScript function to deep-merge two objects, handling arrays, with Jest tests.", "Write a Python asyncio crawler with a concurrency limit and retries.",
    "Implement an LRU cache in Java with O(1) operations.", "Write a Kubernetes manifest for a StatefulSet running PostgreSQL.",
    "Write a Playwright test that logs in and checks the dashboard title.",
]
out = []
for i, q in enumerate(JA + EN + CODE):
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": q}], "max_tokens": 900, "temperature": 0.7}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        m = json.loads(r.read())["choices"][0]["message"]
    for k in ("reasoning_content", "content"):
        if m.get(k):
            out.append(m[k])
    print(i, len(m.get("reasoning_content") or ""), len(m.get("content") or ""), flush=True)
    (Path(__file__).parent / "corpus" / "gen_assistant.txt").write_text("\x1e".join(out), encoding="utf-8")
