"""Curated evaluation Q&A pairs for benchmarking retrieval and generation."""

EVAL_QUESTIONS = [
    # Code Q&A
    {
        "question": "How does Flask's create_app factory pattern work?",
        "expected_keywords": ["factory", "app", "config", "Flask", "register"],
        "expected_files": ["app.py"],
        "category": "code_qa",
        "repo": "flask",
    },
    {
        "question": "How does FastAPI handle dependency injection?",
        "expected_keywords": ["Depends", "dependency", "injection", "parameter"],
        "expected_files": ["dependencies"],
        "category": "code_qa",
        "repo": "fastapi",
    },
    {
        "question": "What is the purpose of Flask's Blueprint class?",
        "expected_keywords": ["Blueprint", "modular", "register", "route", "views"],
        "expected_files": ["blueprints.py"],
        "category": "code_qa",
        "repo": "flask",
    },
    {
        "question": "How does FastAPI generate OpenAPI documentation?",
        "expected_keywords": ["OpenAPI", "schema", "docs", "swagger", "JSON"],
        "expected_files": ["openapi"],
        "category": "code_qa",
        "repo": "fastapi",
    },
    {
        "question": "Where is Flask's request context implemented?",
        "expected_keywords": ["request", "context", "local", "stack", "push"],
        "expected_files": ["ctx.py", "globals"],
        "category": "code_qa",
        "repo": "flask",
    },
    # Documentation
    {
        "question": "How do I install and set up Flask for development?",
        "expected_keywords": ["install", "pip", "venv", "development"],
        "expected_files": ["README", "CONTRIBUTING"],
        "category": "docs",
        "repo": "flask",
    },
    {
        "question": "What are the main features of FastAPI?",
        "expected_keywords": ["fast", "async", "type", "validation", "OpenAPI"],
        "expected_files": ["README"],
        "category": "docs",
        "repo": "fastapi",
    },
    {
        "question": "How do I contribute to the Flask project?",
        "expected_keywords": ["contributing", "pull request", "tests", "fork"],
        "expected_files": ["CONTRIBUTING"],
        "category": "docs",
        "repo": "flask",
    },
    # Incidents
    {
        "question": "What caused the payment service timeout?",
        "expected_keywords": ["database", "connection pool", "index", "timeout"],
        "expected_files": [],
        "category": "incident",
        "repo": "",
    },
    {
        "question": "What are the most common failure patterns in our incidents?",
        "expected_keywords": ["database", "deployment", "memory", "timeout"],
        "expected_files": [],
        "category": "incident",
        "repo": "",
    },
    {
        "question": "Which incidents involved memory issues?",
        "expected_keywords": ["memory", "leak", "OOM", "heap"],
        "expected_files": [],
        "category": "incident",
        "repo": "",
    },
    {
        "question": "What deployment-related incidents have occurred?",
        "expected_keywords": ["deploy", "rollback", "config", "version"],
        "expected_files": [],
        "category": "incident",
        "repo": "",
    },
]
