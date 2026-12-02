import os

from dotenv import load_dotenv

load_dotenv()

MAX_NB_CRAWL = 500
MAX_NB_SHOW = 20
MAX_LLM_TRIALS = 3
TIME_PAUSE_SEC = 15
TIME_PAUSE_CRAWL_SEC = 5  # 필드 간 크롤링 간격 (arXiv throttle 예방)
# MODEL = "gpt-4o"  # "gpt-4-turbo", "gemini-1.5-flash-latest", "gpt-4o-mini"
MODEL = "gpt-5.4-nano"
EMBEDDING_MODEL = "text-embedding-3-small"
MAX_INPUT_TOKENS_FOR_SUMMARIZATION = 6000  # related work 포착 (2048→6000, RW 완전포함 57%→90%)
MAX_OUTPUT_TOKENS_FOR_SUMMARIZATION = 4000  # reasoning + 출력 합산 예산 (max_completion_tokens)
NB_THREADS = 5

# --- on-demand 에이전트 리스너 ---
# 요약(MODEL)과 분리. 도구를 쓰는 대화용. 스모크에서 gpt-5.4보다 Slack 형식
# 지시(링크 <url|글자>, 수식 금지)를 잘 지키고 응답도 빨랐다(3~6초).
AGENT_MODEL = "gpt-5.6-luna"
AGENT_MAX_STEPS = 8  # 도구 호출 왕복 상한
AGENT_DEADLINE_SEC = 90  # 넘기면 그때까지 내용으로 답한다
CONTEXT_TOKEN_BUDGET = 6000  # 스레드 원문에 쓸 예산. 넘치면 요지로 접는다
CONTEXT_MAX_MESSAGES = 60  # conversations_replies로 읽어올 최대 메시지 수

WORKSPACE_CONFIGS = [
    # {
    #     "service_type": "slack",
    #     "workspace": "ai-research-kr",
    #     "allowed_channel": "arxiv",
    #     "allowed_channel_id": "C07PLM4LJGN",
    #     "slack_token": os.getenv("SLACK_TOKEN_AIRKR"),
    #     "fields": ["cs.CL", "cs.IR", "cs.CV", "cs.AI", "cs.LG"],
    # },
    # {
    #     "service_type": "discord",
    #     "workspace": "seungtaek-lab",
    #     "allowed_channel": "arxivbot",
    #     "guild_id": int(os.getenv("DISCORD_GUILD_ID_SEUNGTAEK_LAB")),
    #     "allowed_channel_id": int(os.getenv("DISCORD_CHANNEL_ID_SEUNGTAEK_LAB")),
    #     "discord_token": os.getenv("DISCORD_BOT_TOKEN_SEUNGTAEK_LAB"),
    #     "fields": ["cs.CL", "cs.IR", "cs.CV", "cs.AI"],
    # },
    {
        "service_type": "slack",
        "workspace": "seungtaek-lab",
        "allowed_channel": "arxivbot",          # 배치 게시 채널 이름
        "allowed_channel_id": "C0B7V0V8U7N",        # 배치 채널 ID (리액션 store/harvest용; 미검증)
        # on-demand 요청을 받을 채널 제한. 빈 목록이면 제한 없음 —
        # 봇이 초대된 모든 채널의 멘션과 1:1 DM에 답한다. 시끄러운 채널이
        # 생기면 여기에 ID를 채워 화이트리스트로 되돌린다.
        "listener_channel_ids": [],
        "slack_token": os.getenv("SLACK_TOKEN_SEUNGTAEK_LAB"),
        "app_token": os.getenv("SLACK_APP_TOKEN_SEUNGTAEK_LAB"),  # Socket Mode(xapp-)
        # /gpu 명령이 리포트를 받아 올 서버(~/.ssh/config Host 이름, 이 순서로 붙인다).
        # 비우면 /gpu 를 등록하지 않는다.
        # /gpu 로 조회할 서버의 ssh config Host 별칭(쉼표로). 서버 이름은 저장소에 두지 않는다
        "gpu_status_hosts": [
            h.strip() for h in os.getenv("GPU_STATUS_HOSTS", "").split(",") if h.strip()
        ],
        "fields": ["cs.CL", "cs.IR", "cs.CV", "cs.AI", "cs.RO", "cs.MA"],
    },
    # {
    #     "service_type": "slack",
    #     "workspace": "ai-research-kr",
    #     "allowed_channel": "nlp-research",
    #     "allowed_channel_id": "C062ZEG7U1K",
    #     "slack_token": os.getenv("SLACK_TOKEN_AIRKR"),
    #     "fields": ["cs.CL", "cs.IR"],
    # },
    # {
    #     "service_type": "slack",
    #     "workspace": "ai-research-kr",
    #     "allowed_channel": "vision-research",
    #     "allowed_channel_id": "C0632M8CSCS",
    #     "slack_token": os.getenv("SLACK_TOKEN_AIRKR"),
    #     "fields": ["cs.CV", "cs.AI"],
    # },
    # {
    #     "service_type": "discord",
    #     "workspace": "arxivbot-test",
    #     "allowed_channel": "arxiv",
    #     "guild_id": int(os.getenv("DISCORD_GUILD_ID_TEST")),
    #     "allowed_channel_id": int(os.getenv("DISCORD_CHANNEL_ID_TEST")),
    #     "discord_token": os.getenv("DISCORD_BOT_TOKEN_TEST"),
    #     "fields": ["cs.CL", "cs.IR"],
    # },
    # {
    #     "service_type": "slack",
    #     "workspace": "hist0613",
    #     "allowed_channel": "general",
    #     "allowed_channel_id": "C0GHE21T4",
    #     "slack_token": os.getenv("SLACK_TOKEN_HIST0613"),
    #     "fields": ["cs.CL", "cs.IR", "cs.CV", "cs.AI"],
    # },
]

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

REPO_DIR = os.path.dirname(os.path.abspath(__file__))  # git 저장소 루트

BASE_DIR = os.path.join(REPO_DIR, "cache")  # 캐시(pickle) 저장 위치
if not os.path.exists(BASE_DIR):
    os.makedirs(BASE_DIR)

OLD_PAPER_SET_PATH = os.path.join(BASE_DIR, "old_paper_set_{}.pickle")
PAPER_ABSTRACTS_PATH = os.path.join(BASE_DIR, "paper_abstracts.pickle")
PAPER_FULL_CONTENTS_PATH = os.path.join(BASE_DIR, "paper_full_contents.pickle")
PAPER_SUMMARIZATIONS_PATH = os.path.join(BASE_DIR, "paper_summarizations.pickle")

CACHE_DB_PATH = os.path.join(BASE_DIR, "arxivbot.db")  # 초록·본문·요약·페이지 캐시

# --- 리액션 수집 (Feature 1) ---
REACTIONS_DIR = os.path.join(REPO_DIR, "reactions")  # gitignore됨 (비공개)
if not os.path.exists(REACTIONS_DIR):
    os.makedirs(REACTIONS_DIR)
PAPERS_STORE_PATH = os.path.join(REACTIONS_DIR, "papers.json")
HARVEST_WINDOW_DAYS = 14
REACTION_HASH_SALT = os.getenv("REACTION_HASH_SALT", "")

# --- 배치 요약을 GPU 서버에 맡기기 ---
# "openai": 배치가 MODEL 로 바로 요약한다(예전 방식). "gpu": 서버 slurm job 에 넘기고, 끝난 결과를
# 다음 배치 실행 때 받아 그림과 함께 게시한다. 멘션 답변(리스너)은 어느 쪽이든 OpenAI 를 쓴다.
SUMMARY_BACKEND = os.getenv("SUMMARY_BACKEND", "openai")
# 서버 접속은 ssh config 의 Host 별칭으로만 받는다. 주소·계정·경로는 저장소에 두지 않는다(.env).
GPU_SSH_HOST = os.getenv("GPU_SSH_HOST", "")
GPU_REMOTE_DIR = os.getenv("GPU_REMOTE_DIR", "")
GPU_BATCH_MAX_AGE_HOURS = 36  # 이보다 오래 안 끝난 배치는 버리고 그 논문들을 다시 보낸다
GPU_BATCH_DIR = os.path.join(BASE_DIR, "gpu_batches")  # 배치 상태·받아 온 결과
FIGURE_DIR = os.path.join(BASE_DIR, "figures")  # 대표 그림 PNG
# GPU 배치가 실패·지연되면 알릴 곳. Slack 사용자 ID(봇 DM) 또는 채널 ID. 비우면 로그만
GPU_ALERT_SLACK = os.getenv("GPU_ALERT_SLACK", "")
